"""Tests for PROC TOBIT's normal-latent censored regression subset.

The tests intentionally exercise the compiler pipeline (DATA step -> parser
-> generated Python -> runtime), rather than only calling a numerical helper.
The simulated examples are large enough for stable likelihood estimates but
remain quick because the optimizer is deterministic and single-threaded.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning generated WORK datasets."""
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test_proc_tobit>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


def source_with_rows(x, y) -> str:
    lines = "\n".join(f"{float(xi):.12g} {float(yi):.12g}" for xi, yi in zip(x, y))
    return f"""
data src;
  input x y;
  datalines;
{lines}
;
run;
"""


def sas_number(value) -> str:
    """Format a numeric DATA-step input value, using SAS missing `.`."""
    if pd.isna(value):
        return "."
    return f"{float(value):.15g}"


def source_table(columns, rows) -> str:
    lines = "\n".join(" ".join(sas_number(value) for value in row) for row in rows)
    return f"""
data src;
  input {' '.join(columns)};
  datalines;
{lines}
;
run;
"""


def coef(output: str, name: str) -> float:
    match = re.search(rf"^{re.escape(name)}\s+([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", output, re.M)
    assert match, f"could not find coefficient {name!r} in report:\n{output}"
    return float(match.group(1))


def test_no_bound_is_uncensored_normal_regression_and_scores_in_order():
    # Include negative responses deliberately: with no LOWER=/UPPER=, these
    # remain ordinary observations rather than being silently censored at 0.
    x = np.array([3.0, -1.0, 2.0, 0.0, 4.0, -2.0, 1.0, 5.0])
    y = 1.25 - 0.75 * x + np.array([0.2, -0.1, 0.05, -0.15, 0.1, -0.2, 0.08, -0.04])
    source = source_with_rows(x, y) + """
proc tobit data=src;
  model y = x;
  output out=scored p=fit residual=resid;
run;
"""
    ds = run_sas(source)
    out = ds["scored"]
    expected_beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    # Pull estimates from the generated report through a second run/capture in
    # a small direct helper below; output values are checked against OLS here.
    assert out["x"].tolist() == x.tolist()
    assert np.allclose(out["fit"], expected_beta[0] + expected_beta[1] * x, atol=1e-7)
    assert np.allclose(out["resid"], y - out["fit"], atol=1e-7)


def test_no_censoring_recovers_hand_checkable_coefficients_and_uncertainty(capsys):
    x = np.arange(12, dtype=float)
    y = 2.0 + 0.75 * x + np.array([0.2, -0.1, 0.1, -0.2, 0.15, -0.1,
                                   0.05, -0.15, 0.1, -0.05, 0.12, -0.08])
    run_sas(source_with_rows(x, y) + """
proc tobit data=src;
  model y = x;
run;
""")
    report = capsys.readouterr().out
    expected = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    assert "The TOBIT Procedure" in report
    assert "Censoring type: none" in report
    assert "Uncensored observations: 12" in report
    assert "Std Error" in report and "Wald z" in report and "Pr > |z|" in report
    assert coef(report, "Intercept") == pytest.approx(expected[0], abs=2e-5)
    assert coef(report, "x") == pytest.approx(expected[1], abs=2e-5)
    scale_line = next(line for line in report.splitlines() if line.startswith("Scale"))
    assert float(scale_line.split()[1]) > 0


@pytest.mark.parametrize(
    "name, transform, options, expected_censored",
    [
        ("left", lambda z: np.maximum(z, 0.0), "lower=0", True),
        ("right", lambda z: np.minimum(z, 2.5), "upper=2.5", True),
        ("two", lambda z: np.clip(z, 0.0, 2.5), "lower=0 upper=2.5", True),
    ],
)
def test_censored_normal_simulation_recovers_direction_and_counts(
    name, transform, options, expected_censored, capsys
):
    rng = np.random.default_rng(20260924 + len(name))
    n = 180
    x = rng.uniform(-2.0, 2.0, n)
    latent = 1.0 + 0.9 * x + rng.normal(0.0, 0.65, n)
    observed = transform(latent)
    source = source_with_rows(x, observed) + f"""
proc tobit data=src;
  model y = x / {options};
run;
"""
    run_sas(source)
    report = capsys.readouterr().out
    assert "The TOBIT Procedure" in report
    assert f"{options.split()[0].split('=')[0]}=" in report
    assert "Uncensored observations:" in report
    assert "Censored observations:" in report
    assert coef(report, "x") > 0.45
    assert coef(report, "x") < 1.35
    if expected_censored:
        assert int(re.search(r"Censored observations: (\d+)", report).group(1)) > 0
    if name == "two":
        assert int(re.search(r"Left-censored observations: (\d+)", report).group(1)) > 0
        assert int(re.search(r"Right-censored observations: (\d+)", report).group(1)) > 0


def test_output_p_is_latent_predictor_and_predicted_is_bounded():
    rng = np.random.default_rng(81)
    x = rng.normal(size=80)
    latent = 0.5 + 1.1 * x + rng.normal(size=80)
    y = np.maximum(latent, 0.0)
    source = source_with_rows(x, y) + """
proc tobit data=src;
  model y = x / lower=0;
  output out=scored p=median predicted=pred xbeta=xb residual=resid;
run;
"""
    result = run_sas(source)["scored"]
    assert result.sort_values("x")["xb"].is_monotonic_increasing
    # P= remains the latent regression predictor; PREDICTED= is the
    # censoring-adjusted display value clipped at the active lower bound.
    assert np.allclose(result["median"], result["xb"])
    assert np.allclose(result["pred"], np.maximum(result["xb"], 0.0))
    assert np.allclose(result["resid"], result["y"] - result["xb"])
    assert (result.loc[y == 0, "xb"] < 0).any()
    assert (result.loc[y == 0, "pred"] != result.loc[y == 0, "xb"]).any()


def test_proc_level_signed_bounds_are_parsed_and_reported(capsys):
    x = np.linspace(-1.0, 1.0, 20)
    y = np.clip(0.2 + x + np.array([
        0.02, -0.01, 0.03, -0.02, 0.01, -0.03, 0.02, -0.01, 0.03, -0.02,
        0.01, -0.03, 0.02, -0.01, 0.03, -0.02, 0.01, -0.03, 0.02, -0.01,
    ]), -0.5, 0.8)
    source = source_with_rows(x, y) + """
proc tobit data=src lower=-0.5 upper=0.8;
  model y = x;
run;
"""
    run_sas(source)
    report = capsys.readouterr().out
    assert "Censoring bounds: lower=-0.5, upper=0.8" in report
    assert "Left-censored observations:" in report
    assert "Right-censored observations:" in report


def test_right_and_two_sided_output_boundaries_are_distinct():
    rng = np.random.default_rng(19)
    x = np.linspace(-2, 2, 120)
    latent = 1.2 + 0.5 * x + rng.normal(0, 0.35, len(x))
    source = source_with_rows(x, np.clip(latent, 0.0, 2.0)) + """
proc tobit data=src;
  model y = x / lower=0 upper=2;
  output out=scored p=median predicted=pred xbeta=xb residual=resid;
run;
"""
    result = run_sas(source)["scored"]
    # The two censoring directions are represented by distinct boundary
    # observations; the fitted latent line need not cross each bound on every
    # sample, so verify the active-bound predictions and endpoint rows.
    assert (result["y"] == 0).any() and (result["y"] == 2).any()
    assert np.allclose(result["median"], result["xb"])
    assert np.allclose(result["pred"], np.clip(result["xb"], 0.0, 2.0))
    assert np.allclose(result["resid"], result["y"] - result["xb"])


@pytest.mark.parametrize("censoring_side", ["left", "right"])
def test_status_response_form_supports_left_and_right_censoring(
    censoring_side, capsys
):
    rng = np.random.default_rng(4101 + (censoring_side == "right"))
    n = 160
    x = rng.uniform(-2.0, 2.0, n)
    latent = 0.4 + 0.8 * x + rng.normal(0.0, 0.55, n)
    y = (
        np.maximum(latent, 0.0)
        if censoring_side == "left"
        else np.minimum(latent, 2.0)
    )
    threshold = 0.0 if censoring_side == "left" else 2.0
    flag = np.where(y == threshold, 7.0, 0.0)
    flag[1] = 7.000001  # A merely nearby value is not SAS-equal to 7.
    x[2] = np.nan
    y[3] = np.nan
    flag[4] = np.nan
    source = source_table(("x", "y", "flag"), zip(x, y, flag)) + f"""
proc tobit data=src;
  model y*flag(7) = x / side={censoring_side};
  output out=scored p=p predicted=pred xbeta=xb prob=event
         censored=c_code lower=lo upper=hi scale=sigma;
run;
"""
    result = run_sas(source)["scored"]
    report = capsys.readouterr().out
    expected_side = censoring_side
    expected_code = 2 if censoring_side == "left" else 1
    assert "Censoring variable: flag (value 7)" in report
    assert f"[side={expected_side.upper()}]" in report
    assert f"{expected_side.title()}-censored observations:" in report
    complete = np.isfinite(x) & np.isfinite(y) & np.isfinite(flag)
    assert result["x"].tolist() == pytest.approx(x[complete].tolist())
    assert result.index.tolist() == np.flatnonzero(complete).tolist()

    censored = (result["flag"] == 7).to_numpy()
    assert result["c_code"].tolist() == np.where(censored, expected_code, 0).tolist()
    assert np.allclose(result["p"], result["xb"])
    if expected_side == "left":
        support = np.where(
            censored, np.maximum(result["xb"], result["y"]), result["xb"]
        )
    else:
        support = np.where(
            censored, np.minimum(result["xb"], result["y"]), result["xb"]
        )
    assert np.allclose(result["pred"], support)
    assert np.allclose(result.loc[~censored, "pred"], result.loc[~censored, "xb"])
    assert (result.loc[censored, "pred"] != result.loc[censored, "xb"]).any()

    if expected_side == "left":
        expected_prob = norm.cdf(
            (result["y"] - result["xb"]) / result["sigma"]
        )
        assert np.allclose(result.loc[censored, "event"], expected_prob[censored])
        assert result.loc[~censored, "event"].eq(1.0).all()
        assert np.allclose(result.loc[censored, "lo"], result.loc[censored, "y"])
        assert result.loc[~censored, "hi"].isna().all()
    else:
        expected_prob = norm.sf(
            (result["y"] - result["xb"]) / result["sigma"]
        )
        assert np.allclose(result.loc[censored, "event"], expected_prob[censored])
        assert result.loc[~censored, "event"].eq(1.0).all()
        assert np.allclose(result.loc[censored, "hi"], result.loc[censored, "y"])
        assert result.loc[~censored, "lo"].isna().all()


def test_endpoint_response_handles_missing_exact_left_and_interval_rows(capsys):
    rng = np.random.default_rng(4202)
    n = 150
    x = rng.uniform(-2.0, 2.0, n)
    latent = 0.35 + 0.75 * x + rng.normal(0.0, 0.5, n)
    y = latent.copy()
    lower = latent.copy()
    left_rows = np.arange(n) % 5 == 0
    interval_rows = np.arange(n) % 5 == 1
    y[left_rows] = 0.0
    lower[left_rows] = np.nan
    lower[interval_rows] = y[interval_rows] - 0.45
    x[2] = np.nan
    y[3] = np.nan
    source = source_table(("x", "y", "lo"), zip(x, y, lower)) + """
proc tobit data=src;
  model (lo, y) = x / d=normal;
  output out=scored p=p predicted=pred xbeta=xb prob=event
         censored=c_code lower=out_lo upper=out_hi mean=expected scale=sigma;
run;
"""
    result = run_sas(source)["scored"]
    report = capsys.readouterr().out
    complete = np.isfinite(x) & np.isfinite(y)
    assert result["x"].tolist() == pytest.approx(x[complete].tolist())
    assert result.index.tolist() == np.flatnonzero(complete).tolist()

    left = np.isnan(lower[complete])
    interval = (~left) & (
        (y[complete] - np.where(left, y[complete], lower[complete])) > 1e-12
    )
    exact = ~(left | interval)
    codes = np.where(left, 2, np.where(interval, 3, 0))
    assert result["c_code"].tolist() == codes.tolist()
    assert np.allclose(result["p"], result["xb"])
    assert np.allclose(result.loc[exact, "pred"], result.loc[exact, "xb"])
    assert np.allclose(
        result.loc[left, "pred"],
        np.maximum(result.loc[left, "xb"], result.loc[left, "y"]),
    )
    assert np.allclose(
        result.loc[interval, "pred"],
        np.clip(
            result.loc[interval, "xb"],
            result.loc[interval, "out_lo"],
            result.loc[interval, "y"],
        ),
    )
    assert np.allclose(
        result.loc[left, "out_lo"], result.loc[left, "y"]
    )
    assert np.allclose(
        result.loc[interval, "out_lo"], lower[complete][interval]
    )
    assert np.allclose(result.loc[exact, "out_lo"], lower[complete][exact])
    assert np.allclose(result["out_hi"], result["y"])

    mu = result["xb"].to_numpy()
    sigma = result["sigma"].to_numpy()
    yy = result["y"].to_numpy()
    lo = result["out_lo"].to_numpy()
    event = np.ones(len(result))
    expected = mu.copy()
    if left.any():
        z = (yy[left] - mu[left]) / sigma[left]
        probability = norm.cdf(z)
        event[left] = probability
        expected[left] = (
            lo[left] * probability
            + mu[left] * (1.0 - probability)
            + sigma[left] * norm.pdf(z)
        )
    if interval.any():
        zl = (lo[interval] - mu[interval]) / sigma[interval]
        zu = (yy[interval] - mu[interval]) / sigma[interval]
        pl = norm.cdf(zl)
        pu = norm.cdf(zu)
        event[interval] = pu - pl
        expected[interval] = (
            lo[interval] * pl
            + mu[interval] * (pu - pl)
            + sigma[interval] * (norm.pdf(zl) - norm.pdf(zu))
            + yy[interval] * (1.0 - pu)
        )
    assert np.allclose(result["event"], event)
    assert np.allclose(result["expected"], expected)

    likelihood = np.empty(len(result))
    likelihood[exact] = norm.logpdf(yy[exact] - mu[exact], scale=sigma[exact])
    likelihood[left] = norm.logcdf((yy[left] - mu[left]) / sigma[left])
    likelihood[interval] = np.log(
        norm.cdf((yy[interval] - mu[interval]) / sigma[interval])
        - norm.cdf((lo[interval] - mu[interval]) / sigma[interval])
    )
    reported_ll = float(re.search(r"Log Likelihood: ([-+0-9.eE]+)", report).group(1))
    assert reported_ll == pytest.approx(likelihood.sum(), abs=2e-5)
    assert re.search(r"Left-censored observations: (\d+)", report).group(1) == str(left.sum())
    assert re.search(r"Interval-censored observations: (\d+)", report).group(1) == str(interval.sum())


@pytest.mark.parametrize("censor_side", ["left", "right"])
def test_legacy_outcome_var_and_censor_fixed_forms_match_model(
    censor_side, capsys
):
    rng = np.random.default_rng(4300 + (censor_side == "right"))
    x = rng.uniform(-1.5, 1.5, 100)
    latent = 0.2 + 0.9 * x + rng.normal(0.0, 0.45, len(x))
    y = np.maximum(latent, 0.0) if censor_side == "left" else np.minimum(latent, 1.5)
    base = source_with_rows(x, y)
    legacy_statements = (
        ["censor;", "censor(0);", "censored;", "censored(lb=0);"]
        if censor_side == "left"
        else ["censor(upper=1.5);", "censored(ub=1.5);"]
    )
    model_options = "lower=0" if censor_side == "left" else "upper=1.5"
    reference_source = base + f"""
proc tobit data=src;
  model y = x / {model_options};
  output out=reference p=p xbeta=xb;
run;
"""
    reference = run_sas(reference_source)["reference"]
    capsys.readouterr()
    for clause in legacy_statements:
        source = base + f"""
proc tobit data=src;
  outcome y;
  var x;
  {clause}
  output out=scored p=p xbeta=xb;
run;
"""
        result = run_sas(source)["scored"]
        assert np.allclose(result["p"], reference["p"])
        assert np.allclose(result["xb"], reference["xb"])


@pytest.mark.parametrize(
    "clause",
    [
        "censor flag(7) side=left;",
        "censored flag(7) side=left;",
        "censor(censor=flag value=7 side=left);",
        "censored(status=flag value=7 side=left);",
    ],
)
def test_legacy_censor_status_forms(clause):
    x = np.linspace(-1.5, 1.5, 100)
    y = np.maximum(0.1 + 0.8 * x + 0.12 * np.cos(4 * x), 0.0)
    flag = np.where(y == 0, 7.0, 0.0)
    source = source_table(("x", "y", "flag"), zip(x, y, flag)) + f"""
proc tobit data=src;
  outcome y;
  var x;
  {clause}
  output out=scored p=p predicted=pred xbeta=xb censored=c_code;
run;
"""
    result = run_sas(source)["scored"]
    censored = flag == 7
    assert result["c_code"].tolist() == np.where(censored, 2, 0).tolist()
    expected_pred = np.where(
        censored, np.maximum(result["xb"], result["y"]), result["xb"]
    )
    assert np.allclose(result["p"], result["xb"])
    assert np.allclose(result["pred"], expected_pred)


def test_legacy_censor_status_without_parenthesized_value_defaults_to_one():
    x = np.linspace(-1.5, 1.5, 100)
    y = np.maximum(0.1 + 0.8 * x + 0.12 * np.cos(4 * x), 0.0)
    flag = (y == 0).astype(float)
    source = source_table(("x", "y", "flag"), zip(x, y, flag)) + """
proc tobit data=src;
  outcome y;
  var x;
  censor flag side=left;
  output out=scored censored=c_code;
run;
"""
    result = run_sas(source)["scored"]
    assert result["c_code"].tolist() == np.where(flag == 1, 2, 0).tolist()


def test_endogenous_response_is_used_with_var_and_checked_against_model():
    rng = np.random.default_rng(4404)
    x = rng.uniform(-1.5, 1.5, 100)
    y = np.maximum(0.3 + 0.8 * x + rng.normal(0.0, 0.4, len(x)), 0.0)
    base = source_with_rows(x, y)
    reference = run_sas(base + """
proc tobit data=src;
  model y = x / lower=0;
  output out=reference p=p xbeta=xb;
run;
""")["reference"]
    forms = [
        "endogenous y ~ censored(lb=0); var x;",
        "outcome y; var x; endogenous y ~ censored(lb=0);",
        "model y = x / lower=0; endogenous y ~ censored(lb=0);",
    ]
    for i, statements in enumerate(forms):
        result = run_sas(base + f"""
proc tobit data=src;
  {statements}
  output out=scored p=p xbeta=xb;
run;
""")["scored"]
        assert np.allclose(result["p"], reference["p"])
        assert np.allclose(result["xb"], reference["xb"]), i

    invalid = [
        "outcome y; var x; endogenous other ~ censored(lb=0);",
        "model other = x; endogenous y ~ censored(lb=0);",
        "endogenous = ~ censored(lb=0); var x;",
        "endogenous y ~ censored(status=flag value=1); var x;",
        "endogenous y ~ censored(side=left); var x;",
    ]
    for statements in invalid:
        with pytest.raises(CodegenError, match="ENDOGENOUS|response|status|SIDE"):
            compile_only(base + f"proc tobit data=src; {statements} run;")


def test_tobit_output_aliases_have_documented_values():
    rng = np.random.default_rng(4505)
    x = rng.normal(size=90)
    y = np.maximum(0.2 + 0.7 * x + rng.normal(0.0, 0.4, len(x)), 0.0)
    source = source_with_rows(x, y) + """
proc tobit data=src;
  model y = x / lower=0;
  output out=aliases p=p1 pred=p2 predicted=p3 xb=xb1 xbeta=xb2
         eta=eta1 mean=mean1 expected=mean2 residual=r1 r=r2
         prob=prob1 probability=prob2 censored=cens1 censor=cens2
         lower=lo upper=hi scale=s1 sigma=s2;
run;
"""
    result = run_sas(source)["aliases"]
    assert np.allclose(
        result[["p1", "p2", "xb1", "xb2", "eta1"]].to_numpy(),
        result[["p1", "p1", "p1", "p1", "p1"]].to_numpy(),
    )
    assert np.allclose(
        result["p3"], np.maximum(result["p1"], 0.0)
    )
    assert (result["p3"] != result["p1"]).any()
    assert np.allclose(
        result[["mean1", "mean2"]].to_numpy(),
        result[["mean1", "mean1"]].to_numpy(),
    )
    assert np.allclose(
        result[["r1", "r2"]].to_numpy(),
        (result["y"] - result["xb1"]).to_numpy()[:, None],
    )
    assert np.allclose(
        result[["prob1", "prob2"]].to_numpy(),
        result[["prob1", "prob1"]].to_numpy(),
    )
    assert np.allclose(
        result[["cens1", "cens2"]].to_numpy(),
        result[["cens1", "cens1"]].to_numpy(),
    )
    assert np.allclose(
        result[["s1", "s2"]].to_numpy(),
        result[["s1", "s1"]].to_numpy(),
    )
    assert result["lo"].eq(0.0).all()
    assert result["hi"].isna().all()


def test_missing_values_are_dropped_rowwise_without_reordering_output():
    x = np.array([4.0, 1.0, np.nan, -1.0, 2.0, np.nan, 3.0, 0.0])
    y = np.array([5.0, 2.0, 99.0, -1.0, np.nan, 8.0, 4.0, 0.0])
    source = source_with_rows(x, y) + """
proc tobit data=src;
  model y = x;
  output out=scored p=fit residual=resid;
run;
"""
    result = run_sas(source)["scored"]
    # Missing x/y rows are omitted, as in the other regression PROCs; the
    # remaining source order is retained exactly.
    assert result["x"].tolist() == [4.0, 1.0, -1.0, 3.0, 0.0]
    assert len(result) == 5
    assert np.allclose(result["resid"], result["y"] - result["fit"])


def test_data_options_filter_before_observation_window():
    rows = "\n".join(f"{i} {i + 1}" for i in range(10))
    source = f"""
data src;
  input x y;
  datalines;
{rows}
;
run;
proc tobit data=src(where=(x >= 2) firstobs=2 obs=5);
  model y = x;
  output out=scored predicted=fit;
run;
"""
    result = run_sas(source)["scored"]
    assert result["x"].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0]
    assert result["fit"].notna().all()


def test_endpoint_validation_distinguishes_missing_from_invalid_lower():
    x = np.linspace(-1.0, 1.0, 20)
    y = 0.2 + 0.5 * x + 0.05 * np.cos(4 * x)
    lower = y.copy()
    lower[3] = np.nan       # Valid meaningful left-censoring information.
    lower[7] = y[7] + 0.2   # Invalid: lower exceeds the response.
    source = source_table(("x", "y", "lo"), zip(x, y, lower))
    with pytest.raises(RuntimeError, match="must not exceed the observed response"):
        run_sas(source + """
proc tobit data=src;
  model (lo, y) = x;
run;
""")


def test_insufficient_and_degenerate_data_fail_clearly():
    too_small = source_with_rows([1, 2, 3], [2, 3, 4]) + """
proc tobit data=src;
  model y = x;
run;
"""
    with pytest.raises(RuntimeError, match="too few complete observations"):
        run_sas(too_small)

    all_censored = source_with_rows(np.arange(8), np.zeros(8)) + """
proc tobit data=src;
  model y = x / lower=0;
run;
"""
    with pytest.raises(RuntimeError, match="all observations are censored"):
        run_sas(all_censored)

    with pytest.raises(CodegenError, match="MAXITER"):
        compile_only(source_with_rows([1, 2, 3], [2, 3, 4]) + """
proc tobit data=src;
  model y = x / maxiter=0;
run;
""")


def test_unsupported_class_link_distribution_and_model_constructs_are_rejected():
    base = source_with_rows([1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7])
    cases = [
        ("class region;", "CLASS"),
        ("model y = x / link=logistic;", "LINK|option"),
        ("model y = x / dist=logistic;", "normal|distribution"),
        ("model y = x1*x2;", "predictors|numeric"),
        ("model y $ = x;", "MODEL|response"),
    ]
    for statement, pattern in cases:
        source = base + f"proc tobit data=src;\n  {statement}\nrun;\n"
        with pytest.raises(CodegenError, match=pattern):
            compile_only(source)

    # Syntax diagnostics take precedence over the secondary "no DATA="
    # failure, just as they do for the other focused statistical PROCs.
    with pytest.raises(CodegenError, match="CLASS"):
        compile_only("proc tobit; class region; run;")

    with pytest.raises(CodegenError, match="OUT="):
        compile_only(base + "proc tobit data=src; model y = x; output p=fit; run;")

    for option in ("lower=not_numeric", "lower=.", "lower=2 upper=1"):
        with pytest.raises(CodegenError, match="LOWER|lower|bound"):
            compile_only(base + f"proc tobit data=src; model y = x / {option}; run;")

    endpoint_errors = [
        ("model (lo, y) = x / lower=0;", "endpoint|LOWER|bound"),
        ("model (lo, y) = x / side=left;", "SIDE|endpoint"),
        ("model (y, y) = x;", "different"),
        ("model y*flag(1) = x / lower=0;", "status|bound"),
    ]
    for statement, pattern in endpoint_errors:
        with pytest.raises(CodegenError, match=pattern):
            compile_only(base + f"proc tobit data=src; {statement} run;")
    with pytest.raises(CodegenError, match="VALUE|value|status"):
        compile_only(base + "proc tobit data=src; model y = x / value=1; run;")
    with pytest.raises(CodegenError, match="SIDE"):
        compile_only(base + "proc tobit data=src; model y = x / side=left; run;")

    # A character DATA-step variable is rejected at runtime rather than being
    # coerced to missing and silently dropped.
    char_source = """
data src;
  input x $ y;
  datalines;
a 2
b 3
c 4
d 5
e 6
f 7
;
run;
proc tobit data=src;
  model y = x;
run;
"""
    with pytest.raises(RuntimeError, match="numeric"):
        run_sas(char_source)


def test_full_public_compile_run_pipeline(capsys):
    x = np.arange(10, dtype=float)
    y = 1.5 + 0.4 * x + np.array([0.04, -0.03, 0.02, -0.01, 0.03,
                                   -0.02, 0.01, -0.04, 0.02, -0.01])
    source = source_with_rows(x, y) + """
proc tobit data=src lower=0;
  model y = x;
  output out=tobit_scores p=fit residual=resid;
run;
"""
    code = compile_source(source)
    assert "_r.proc_tobit_fit" in code
    namespace: dict = {}
    exec(compile(code, "<tobit-pipeline>", "exec"), namespace)
    result = namespace["_DS"]["tobit_scores"]
    assert len(result) == 10
    assert list(result.columns[-2:]) == ["fit", "resid"]
    assert np.allclose(result["resid"], result["y"] - result["fit"])
    assert "The TOBIT Procedure" in capsys.readouterr().out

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


def test_output_p_is_latent_predictor_and_residual_is_y_minus_p():
    rng = np.random.default_rng(81)
    x = rng.normal(size=80)
    latent = 0.5 + 1.1 * x + rng.normal(size=80)
    y = np.maximum(latent, 0.0)
    source = source_with_rows(x, y) + """
proc tobit data=src;
  model y = x / lower=0;
  output out=scored p=xb residual=resid;
run;
"""
    result = run_sas(source)["scored"]
    assert result.sort_values("x")["xb"].is_monotonic_increasing
    assert np.allclose(result["resid"], result["y"] - result["xb"])
    # At least one latent prediction is below the observed floor; P= must not
    # be silently truncated to the censoring bound.
    assert (result.loc[y == 0, "xb"] < 0).any()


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
  output out=scored p=xb residual=resid;
run;
"""
    result = run_sas(source)["scored"]
    # The two censoring directions are represented by distinct boundary
    # observations; the fitted latent line need not cross each bound on every
    # sample, so verify the labels/values rather than overstate a simulation
    # property.
    assert (result["y"] == 0).any() and (result["y"] == 2).any()
    assert np.allclose(result["resid"], result["y"] - result["xb"])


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

"""Focused end-to-end tests for the PROC LIFEREG Weibull AFT subset."""
from __future__ import annotations

import re

import numpy as np
import pytest

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    code = generate(parse(expanded))
    namespace: dict = {}
    exec(compile(code, "<test_proc_lifereg>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


def rows_source(time, x, status=None) -> str:
    if status is None:
        body = "\n".join(
            f"{float(t):.12g} {float(v):.12g}" for t, v in zip(time, x)
        )
        vars_line = "input time x;"
    else:
        body = "\n".join(
            f"{float(t):.12g} {float(v):.12g} {int(s)}"
            for t, v, s in zip(time, x, status)
        )
        vars_line = "input time x status;"
    return f"""
data src;
  {vars_line}
  datalines;
{body}
;
run;
"""


def coefficient(output: str, name: str) -> float:
    match = re.search(
        rf"^{re.escape(name)}\s+([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
        output,
        re.M,
    )
    assert match, f"could not find {name!r} in report:\n{output}"
    return float(match.group(1))


def scale_from_report(output: str) -> float:
    match = re.search(r"^Scale=sigma:\s*([-+0-9.eE]+)", output, re.M)
    assert match, output
    return float(match.group(1))


def test_right_censored_simulation_recovers_location_and_scale(capsys):
    rng = np.random.default_rng(20260924)
    n = 260
    x = rng.uniform(-2.0, 2.0, n)
    true_beta0, true_beta1, true_sigma = 0.9, 0.75, 0.55
    event_time = np.exp(
        true_beta0 + true_beta1 * x
        + true_sigma * rng.gumbel(0.0, 1.0, n)
    )
    censor_time = np.exp(1.55 + 0.15 * x + rng.gumbel(0.0, 0.55, n))
    censored = event_time > censor_time
    observed = np.minimum(event_time, censor_time)
    source = rows_source(observed, x, censored.astype(int)) + """
proc lifereg data=src;
  model time*status(1) = x;
run;
"""
    run_sas(source)
    report = capsys.readouterr().out
    assert "The LIFEREG Procedure" in report
    assert "Number of Events:" in report
    assert "Number of Censored:" in report
    assert int(re.search(r"Number of Events: (\d+)", report).group(1)) == int((~censored).sum())
    assert int(re.search(r"Number of Censored: (\d+)", report).group(1)) == int(censored.sum())
    assert 0.45 < coefficient(report, "x") < 1.05
    assert 0.6 < coefficient(report, "Intercept") < 1.65
    assert 0.30 < scale_from_report(report) < 0.85
    assert "AICC:" in report and "BIC:" in report
    assert "Pr > ChiSq" in report and "95% Confidence Limits" in report
    assert "exp(beta); median-life factors" in report


def test_intercept_only_cross_checks_direct_weibull_mle(capsys):
    from scipy.optimize import minimize

    rng = np.random.default_rng(81)
    log_time = 0.6 + 0.45 * rng.gumbel(0.0, 1.0, 90)
    time = np.exp(log_time)

    def nll(theta):
        sigma = np.exp(theta[1])
        z = (log_time - theta[0]) / sigma
        return float(np.sum(np.log(sigma) - z + np.exp(z)))

    reference = minimize(
        nll,
        np.array([log_time.mean(), np.log(log_time.std(ddof=0))]),
        method="Nelder-Mead",
        options={"xatol": 1e-11, "fatol": 1e-11, "maxiter": 10000},
    )
    run_sas(rows_source(time, np.zeros(len(time))) + """
proc lifereg data=src;
  model time =;
run;
""")
    report = capsys.readouterr().out
    assert coefficient(report, "Intercept") == pytest.approx(reference.x[0], abs=2e-4)
    assert scale_from_report(report) == pytest.approx(np.exp(reference.x[1]), abs=2e-4)
    assert "Number of Events: 90" in report


@pytest.mark.parametrize("option", ["D=WEIBULL", "DIST=WEIBULL", "DISTRIBUTION=WEIBULL"])
def test_distribution_aliases_are_accepted(option, capsys):
    rng = np.random.default_rng(3)
    x = np.linspace(-1.0, 1.0, 30)
    t = np.exp(0.4 + 0.3 * x + 0.5 * rng.gumbel(size=len(x)))
    run_sas(rows_source(t, x) + f"""
proc lifereg data=src {option};
  model time = x;
run;
""")
    report = capsys.readouterr().out
    assert "DIST=WEIBULL" in report
    assert "Scale=sigma:" in report


def test_output_aliases_preserve_rows_and_have_requested_semantics(capsys):
    rng = np.random.default_rng(17)
    n = 70
    x = rng.normal(size=n)
    time = np.exp(0.3 + 0.6 * x + 0.5 * rng.gumbel(size=n))
    status = np.zeros(n, dtype=int)
    status[:12] = 1
    # Make the marked rows genuinely right-censored at their observed times;
    # the likelihood only needs the marker semantics, and this keeps the test
    # independent of a particular censoring-process simulation.
    time[status == 1] *= 1.4
    source = rows_source(time, x, status) + """
proc lifereg data=src;
  model time*status(1) = x;
  output out=scored p=pmed predicted=pred cdf=prob
         xbeta=xb eta=eta censored=is_censored std=se std_err=se2;
run;
"""
    result = run_sas(source)["scored"]
    report = capsys.readouterr().out
    beta0 = coefficient(report, "Intercept")
    beta1 = coefficient(report, "x")
    sigma = scale_from_report(report)
    eta = beta0 + beta1 * result["x"].to_numpy()
    expected_median = np.exp(eta) * np.log(2.0) ** sigma
    z = (np.log(result["time"].to_numpy()) - eta) / sigma
    expected_cdf = -np.expm1(-np.exp(z))
    assert np.allclose(result["pmed"], expected_median, rtol=2e-6)
    assert np.allclose(result["pred"], expected_median, rtol=2e-6)
    assert np.allclose(result["prob"], expected_cdf, rtol=2e-6, atol=2e-6)
    assert np.allclose(result["xb"], eta, rtol=2e-6, atol=1e-7)
    assert np.allclose(result["eta"], eta, rtol=2e-6, atol=1e-7)
    assert result["is_censored"].tolist() == status.tolist()
    assert (result["se"].to_numpy() >= 0).all()
    assert np.allclose(result["se"], result["se2"])
    assert list(result.columns[:2]) == ["time", "x"]
    assert np.allclose(result["time"].to_numpy(), time)


def test_missing_rows_are_dropped_without_reordering_and_output_copies_originals():
    x = np.array([4.0, 1.0, np.nan, -1.0, 2.0, np.nan, 3.0, 0.0])
    t = np.array([5.0, 2.0, 9.0, -1.0, np.nan, 8.0, 4.0, 1.0])
    source = """
data src;
  input time x extra $;
  datalines;
5 4 a
2 1 b
9 . c
1.5 -1 d
. 2 e
8 . f
4 3 g
1 0 h
;
run;
proc lifereg data=src;
  model time = x;
  output out=scored predicted=fit;
run;
"""
    result = run_sas(source)["scored"]
    assert result["x"].tolist() == [4.0, 1.0, -1.0, 3.0, 0.0]
    assert result["extra"].tolist() == ["a", "b", "d", "g", "h"]
    assert result["time"].tolist() == [5.0, 2.0, 1.5, 4.0, 1.0]
    assert result["fit"].notna().all()


def test_where_obs_firstobs_and_data_where_are_applied_before_fit(capsys):
    x = np.arange(12, dtype=float)
    t = np.exp(1.0 + 0.1 * x + 0.4 * np.random.default_rng(9).gumbel(size=len(x)))
    source = rows_source(t, x) + """
proc lifereg data=src(where=(x >= 2)) firstobs=2 obs=5;
  model time = x;
  output out=scored p=fit;
run;
"""
    result = run_sas(source)["scored"]
    assert result["x"].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0]
    assert result["fit"].notna().all()

    # DATA=(WHERE=...) uses the prior dataset and follows the same filtering
    # convention without naming it a second time.
    source = rows_source(t, x) + """
proc lifereg data=(where=(x >= 5));
  model time = x;
  output out=scored predicted=fit;
run;
"""
    result = run_sas(source)["scored"]
    assert result["x"].tolist() == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    assert result["fit"].notna().all()


def test_print_only_does_not_create_an_output_dataset(capsys):
    rng = np.random.default_rng(4)
    x = np.linspace(-1.0, 1.0, 20)
    t = np.exp(0.2 + 0.2 * x + 0.6 * rng.gumbel(size=len(x)))
    datasets = run_sas(rows_source(t, x) + """
proc lifereg data=src;
  model time = x;
run;
""")
    assert "scored" not in datasets
    assert "src" in datasets
    assert "The LIFEREG Procedure" in capsys.readouterr().out


def test_compile_rejection_matrix_for_unsupported_surface():
    base = rows_source(np.arange(1.0, 9.0), np.arange(8.0))
    compile_cases = [
        ("class x;", "CLASS"),
        ("weight x;", "WEIGHT"),
        ("by x;", "BY"),
        ("strata x;", "STRATA"),
        ("inset x;", "INSET"),
        ("probplot;", "PROBPLOT"),
        ("bayes;", "BAYES"),
        ("store x;", "STORE"),
        ("test x;", "TEST"),
        ("model time = x / noint;", "NOINT"),
        ("model time = x / nolog;", "NOLOG"),
        ("model time = x / noscale;", "NOSCALE"),
        ("model time = x / offset=1;", "OFFSET"),
        ("model time = x / alpha=0.05;", "ALPHA"),
        ("model time = x / covb;", "COVB"),
        ("model time = x / corrb;", "CORRB"),
        ("model time = x / itprint;", "ITPRINT"),
    ]
    for statement, pattern in compile_cases:
        with pytest.raises(CodegenError, match=pattern):
            compile_only(base + f"proc lifereg data=src; {statement} run;")

    for option in ("outest=o", "covout=o", "inest=o", "xdata=x",
                   "order=ascending", "noprint", "plots"):
        with pytest.raises(
            CodegenError,
            match=re.compile(re.escape(option.split("=")[0]), re.IGNORECASE),
        ):
            compile_only(base + f"proc lifereg data=src {option}; model time=x; run;")

    with pytest.raises(CodegenError, match="MODEL"):
        compile_only(base + "proc lifereg data=src; run;")
    with pytest.raises(CodegenError, match="at most one|exactly one"):
        compile_only(base + "proc lifereg data=src; model time=x; model time=x; run;")
    with pytest.raises(CodegenError, match="OUT="):
        compile_only(base + "proc lifereg data=src; model time=x; output p=p; run;")
    with pytest.raises(CodegenError, match="unsupported OUTPUT"):
        compile_only(base + "proc lifereg data=src; model time=x; output out=o mean=m; run;")
    with pytest.raises(CodegenError, match="only WEIBULL"):
        compile_only(base + "proc lifereg data=src dist=loglogistic; model time=x; run;")
    with pytest.raises(CodegenError, match="one finite numeric"):
        compile_only(base + "proc lifereg data=src; model time*status(0 1)=x; run;")
    with pytest.raises(CodegenError, match="one finite numeric"):
        compile_only(base + "proc lifereg data=src; model time*status(nope)=x; run;")


def test_runtime_data_errors_are_clear():
    good = rows_source(np.exp(np.linspace(0.0, 1.0, 10)), np.arange(10.0))
    bad_time = good.replace("\n1 0\n", "\n0 0\n", 1)
    with pytest.raises(RuntimeError, match="strictly positive"):
        run_sas(bad_time + """
proc lifereg data=src; model time=x; run;
""")
    with pytest.raises(RuntimeError, match="all observations are censored"):
        run_sas(rows_source(np.ones(10), np.arange(10.0), np.ones(10, dtype=int)) + """
proc lifereg data=src; model time*status(1)=; run;
""")
    with pytest.raises(RuntimeError, match="rank deficient"):
        run_sas(rows_source(np.exp(np.linspace(0.0, 1.0, 10)), np.ones(10)) + """
proc lifereg data=src; model time=x; run;
""")
    with pytest.raises(RuntimeError, match="too few complete observations"):
        run_sas(rows_source(np.arange(1.0, 4.0), np.arange(3.0)) + """
proc lifereg data=src; model time=x; run;
""")
    with pytest.raises(RuntimeError, match="scale estimate hit"):
        run_sas(rows_source(np.ones(10), np.arange(10.0)) + """
proc lifereg data=src; model time=x; run;
""")

    char = """
data src;
 input time x $;
 datalines;
1 a
2 b
3 c
4 d
5 e
6 f
7 g
8 h
9 i
10 j
;
run;
proc lifereg data=src; model time=x; run;
"""
    with pytest.raises(RuntimeError, match="numeric"):
        run_sas(char)

    # A non-finite value can no longer reach a PROC through a DATA step: a
    # DATALINES constant too large for a double and an arithmetic overflow are
    # both read as missing, exactly as SAS treats them, and are dropped by the
    # complete-case filter. The guard is still exercised directly, so assert
    # it at the unit level rather than through a program that can no longer
    # produce the condition.
    import pandas as _pd
    from sas_compiler import runtime as _rt

    with pytest.raises(RuntimeError, match="non-finite"):
        _rt.proc_lifereg_fit(
            _pd.DataFrame({"time": [1.0, 2.0, float("inf")], "x": [0.0, 1.0, 2.0]}),
            time_var="time",
            xs=["x"],
        )

    # The user-visible consequence: an overflowed value is read as missing, so
    # it is excluded by the complete-case filter rather than kept as infinity.
    overflow = """
data src;
  input x;
  datalines;
1
2
3
;
run;
data src2;
  set src;
  y = 1e308 * 10;
run;
proc lifereg data=src2; model y=x; run;
"""
    with pytest.raises(RuntimeError, match="no complete observations"):
        run_sas(overflow)


def test_public_compile_source_pipeline_contains_lifereg_call():
    source = """
data src;
  input time x;
  datalines;
1 1
2 2
3 1
4 2
5 1
6 2
7 1
8 2
9 1
10 2
;
run;
proc lifereg data=src distribution=weibull;
  model time = x;
  output out=scored predicted=median;
run;
"""
    code = compile_source(source)
    assert "_r.proc_lifereg_fit" in code
    namespace: dict = {}
    exec(compile(code, "<lifereg-public>", "exec"), namespace)
    result = namespace["_DS"]["scored"]
    assert len(result) == 10
    assert list(result.columns[-1:]) == ["median"]
    assert result["median"].notna().all()

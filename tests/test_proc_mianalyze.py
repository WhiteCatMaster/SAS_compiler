import math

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


# The same m=5 imputation results used across these tests: point estimates
# and standard errors for a single parameter b1 (from, say, 5 separate
# PROC REG fits on 5 multiply-imputed copies of a dataset).
B1_ESTIMATES = [10.0, 12.0, 11.0, 13.0, 9.0]
B1_STDERRS = [1.0, 1.2, 0.9, 1.1, 1.0]


def _rubin_pool(estimates, stderrs):
    """Reference (hand-worked) Rubin's-rules pooling, independent of the
    compiler, used to check the runtime's own arithmetic."""
    m = len(estimates)
    q_bar = sum(estimates) / m
    u_bar = sum(se ** 2 for se in stderrs) / m
    b = sum((e - q_bar) ** 2 for e in estimates) / (m - 1)
    t = u_bar + (1 + 1 / m) * b
    se_pooled = math.sqrt(t)
    dof = (m - 1) * (1 + u_bar / ((1 + 1 / m) * b)) ** 2
    fmi = (1 + 1 / m) * b / t
    tcrit = _stats.t.ppf(0.975, dof)
    lclm = q_bar - tcrit * se_pooled
    uclm = q_bar + tcrit * se_pooled
    return dict(q_bar=q_bar, u_bar=u_bar, b=b, t=t, se=se_pooled, dof=dof,
                fmi=fmi, lclm=lclm, uclm=uclm)


def test_mianalyze_pools_single_parameter_matches_hand_computation(capsys):
    expected = _rubin_pool(B1_ESTIMATES, B1_STDERRS)
    src = f"""
    data results;
      input b1 b1_se;
      datalines;
    10 1.0
    12 1.2
    11 0.9
    13 1.1
    9 1.0
    ;
    run;
    proc mianalyze data=results;
      modeleffects b1;
      stderr b1_se;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The MIANALYZE Procedure" in out
    assert "Parameter Estimates" in out
    assert f"{expected['q_bar']:.4f}" in out
    assert f"{expected['se']:.4f}" in out
    assert f"{expected['fmi']:.4f}" in out
    assert f"{expected['dof']:.2f}" in out
    assert f"{expected['lclm']:.4f}" in out
    assert f"{expected['uclm']:.4f}" in out


def test_mianalyze_out_dataset_values_match_hand_computation():
    expected = _rubin_pool(B1_ESTIMATES, B1_STDERRS)
    src = """
    data results;
      input b1 b1_se;
      datalines;
    10 1.0
    12 1.2
    11 0.9
    13 1.1
    9 1.0
    ;
    run;
    proc mianalyze data=results out=pooled;
      modeleffects b1;
      stderr b1_se;
    run;
    """
    ds = run_sas(src)
    pooled = ds["pooled"]

    assert len(pooled) == 1
    row = pooled.iloc[0]
    assert row["Parameter"] == "b1"
    assert row["Estimate"] == pytest.approx(expected["q_bar"])
    assert row["StdErr"] == pytest.approx(expected["se"])
    assert row["DF"] == pytest.approx(expected["dof"])
    assert row["LCLMean"] == pytest.approx(expected["lclm"])
    assert row["UCLMean"] == pytest.approx(expected["uclm"])
    assert row["FMI"] == pytest.approx(expected["fmi"])


def test_mianalyze_multiple_parameters_one_row_each(capsys):
    b0_estimates = [5.0, 6.0, 4.0, 7.0, 3.0]
    b0_stderrs = [0.5, 0.6, 0.4, 0.7, 0.3]
    expected_b0 = _rubin_pool(b0_estimates, b0_stderrs)
    expected_b1 = _rubin_pool(B1_ESTIMATES, B1_STDERRS)

    src = """
    data results;
      input b0 b0_se b1 b1_se;
      datalines;
    5 0.5 10 1.0
    6 0.6 12 1.2
    4 0.4 11 0.9
    7 0.7 13 1.1
    3 0.3 9 1.0
    ;
    run;
    proc mianalyze data=results out=pooled;
      modeleffects b0 b1;
      stderr b0_se b1_se;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    pooled = ds["pooled"]

    assert len(pooled) == 2
    assert list(pooled["Parameter"]) == ["b0", "b1"]
    row0 = pooled.iloc[0]
    row1 = pooled.iloc[1]
    assert row0["Estimate"] == pytest.approx(expected_b0["q_bar"])
    assert row0["FMI"] == pytest.approx(expected_b0["fmi"])
    assert row1["Estimate"] == pytest.approx(expected_b1["q_bar"])
    assert row1["FMI"] == pytest.approx(expected_b1["fmi"])
    assert out.count("The MIANALYZE Procedure") == 1


def test_mianalyze_requires_modeleffects_statement():
    src = """
    data results;
      input b1 b1_se;
      datalines;
    10 1.0
    12 1.2
    ;
    run;
    proc mianalyze data=results;
      stderr b1_se;
    run;
    """
    with pytest.raises(CodegenError, match="MODELEFFECTS"):
        run_sas(src)


def test_mianalyze_requires_stderr_statement():
    src = """
    data results;
      input b1 b1_se;
      datalines;
    10 1.0
    12 1.2
    ;
    run;
    proc mianalyze data=results;
      modeleffects b1;
    run;
    """
    with pytest.raises(CodegenError, match="STDERR"):
        run_sas(src)


def test_mianalyze_mismatched_modeleffects_stderr_counts():
    src = """
    data results;
      input b0 b0_se b1;
      datalines;
    5 0.5 10
    6 0.6 12
    ;
    run;
    proc mianalyze data=results;
      modeleffects b0 b1;
      stderr b0_se;
    run;
    """
    with pytest.raises(CodegenError, match="same number"):
        run_sas(src)


def test_mianalyze_requires_at_least_two_imputations():
    src = """
    data results;
      input b1 b1_se;
      datalines;
    10 1.0
    ;
    run;
    proc mianalyze data=results;
      modeleffects b1;
      stderr b1_se;
    run;
    """
    with pytest.raises(ValueError, match="at least 2 imputations"):
        run_sas(src)

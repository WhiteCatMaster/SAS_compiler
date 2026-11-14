"""Tests for PROC SURVEYLOGISTIC (survey-weighted binary logistic
regression via statsmodels GLM-Binomial, WEIGHT-only -- no STRATA/CLUSTER
design-based variance estimation; see codegen._gen_proc_surveylogistic and
runtime.proc_surveylogistic_fit docstrings for the documented scope cuts
and weighting convention)."""
import re

import pandas as pd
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


def _extract_coef(output: str, name: str) -> float:
    """Pull a coefficient value out of either a statsmodels GLM summary row
    or a SAS-style LOGISTIC parameter-estimates row (name  DF  estimate ...)."""
    # SAS-style: variable DF estimate (DF is always 1)
    m = re.search(rf"^{re.escape(name)}\s+1\s+([-\d.]+)", output, re.M)
    if m:
        return float(m.group(1))
    m = re.search(rf"^{re.escape(name)}\s+([-\d.]+)", output, re.M)
    assert m, f"could not find coefficient {name!r} in output:\n{output}"
    return float(m.group(1))


_WEIGHTED_DATA = """
data src;
  input x y w;
  datalines;
1 0 1
2 0 1
3 1 2
4 0 1
5 1 1
6 1 2
7 0 1
8 1 1
9 1 3
10 1 1
;
run;
"""


# ---------------- weighted fit: cross-checked against a direct GLM fit ----------------
def test_surveylogistic_weighted_matches_direct_glm_var_weights_fit(capsys):
    src = _WEIGHTED_DATA + """
    proc surveylogistic data=src;
      model y = x;
      weight w;
      output out=scored p=predicted;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    assert "The SURVEYLOGISTIC Procedure" in out
    assert "Weight Variable: w" in out
    slope = _extract_coef(out, "x")

    # Cross-check against calling statsmodels GLM directly with the same
    # var_weights convention runtime.proc_surveylogistic_fit documents.
    import statsmodels.api as sm

    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "y": [0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
        "w": [1, 1, 2, 1, 1, 2, 1, 1, 3, 1],
    })
    X = sm.add_constant(df["x"].astype(float))
    expected = sm.GLM(df["y"], X, family=sm.families.Binomial(),
                       var_weights=df["w"].astype(float)).fit()
    # The printed summary table only carries 4 decimal digits, so compare
    # at that precision rather than statsmodels' full float precision.
    assert slope == pytest.approx(expected.params["x"], abs=5e-4)

    scored = ds["scored"]
    assert scored["predicted"].between(0, 1).all()


# ---------------- unweighted fallback matches plain PROC LOGISTIC ----------------
def test_surveylogistic_without_weight_matches_plain_logistic(capsys):
    data = """
    data src;
      input hours pass;
      datalines;
    1 0
    2 0
    3 0
    4 1
    5 0
    6 1
    7 1
    8 0
    9 1
    10 1
    ;
    run;
    """
    ds1 = run_sas(data + """
    proc logistic data=src;
      model pass = hours;
    run;
    """)
    out_logistic = capsys.readouterr().out
    logistic_slope = _extract_coef(out_logistic, "hours")

    ds2 = run_sas(data + """
    proc surveylogistic data=src;
      model pass = hours;
    run;
    """)
    out_survey = capsys.readouterr().out
    assert "Weight Variable: (none" in out_survey
    survey_slope = _extract_coef(out_survey, "hours")

    assert survey_slope == pytest.approx(logistic_slope, abs=1e-4)


# ---------------- OUTPUT OUT= P= predicted probabilities ----------------
def test_surveylogistic_output_out_p_predicted_probabilities_in_unit_interval():
    src = """
    data src;
      input hours pass w;
      datalines;
    1 0 1
    2 0 2
    3 0 1
    4 1 1
    5 0 1
    6 1 2
    7 1 1
    8 0 1
    9 1 1
    10 1 1
    ;
    run;
    proc surveylogistic data=src;
      model pass = hours;
      weight w;
      output out=scored p=predicted_prob;
    run;
    """
    ds = run_sas(src)
    df = ds["scored"]
    assert len(df) == 10
    assert "predicted_prob" in df.columns
    assert (df["predicted_prob"] > 0).all()
    assert (df["predicted_prob"] < 1).all()


# ---------------- compile-time validation ----------------
def test_surveylogistic_requires_model_statement():
    src = """
    data src;
      x = 1;
    run;
    proc surveylogistic data=src;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_surveylogistic_rejects_strata_statement():
    src = _WEIGHTED_DATA + """
    proc surveylogistic data=src;
      model y = x;
      strata w;
    run;
    """
    with pytest.raises(CodegenError, match="STRATA"):
        run_sas(src)


def test_surveylogistic_rejects_cluster_statement():
    src = _WEIGHTED_DATA + """
    proc surveylogistic data=src;
      model y = x;
      cluster w;
    run;
    """
    with pytest.raises(CodegenError, match="CLUSTER"):
        run_sas(src)


def test_surveylogistic_non_binary_response_raises_error():
    src = """
    data src;
      input x y;
      datalines;
    1 0
    2 1
    3 2
    4 1
    5 0
    ;
    run;
    proc surveylogistic data=src;
      model y = x;
    run;
    """
    with pytest.raises(RuntimeError, match="binary"):
        run_sas(src)

"""Tests for PROC VARCOMP, scoped down to the simplest, most common case: a
one-way random-effects model with a single CLASS grouping variable, fit via
the classic ANOVA method-of-moments estimator (METHOD=TYPE1, real SAS
VARCOMP's own default):

    proc varcomp data=in;
      class groupvar;
      model y = groupvar;
    run;

Multi-factor nested/crossed models (2+ CLASS variables) and other METHOD=
values (REML/ML/MIVQUE0/GRR) are out of scope and raise a compile error."""
import re

import numpy as np
import pandas as pd
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def _extract_estimate(output: str, label: str) -> float:
    m = re.search(rf"^{re.escape(label)}\s+([-\d.]+)\s+([-\d.]+)\s*$", output, re.M)
    assert m, f"could not find {label!r} row in output:\n{output}"
    return float(m.group(1)), float(m.group(2))


# ---------------- balanced design, clearly nonzero group variance ----------------
def test_varcomp_balanced_design_recovers_group_variance(capsys):
    """Balanced one-way design: 5 groups x 20 obs, each group's mean shifted
    well apart, with modest within-group noise. The between-group variance
    component should come out clearly positive and much larger than the
    residual, and both percentages should sum to 100."""
    rng = np.random.default_rng(0)
    group_means = {"A": 0.0, "B": 20.0, "C": 40.0, "D": 60.0, "E": 80.0}
    rows = []
    for g, mu in group_means.items():
        for _ in range(20):
            rows.append((g, mu + rng.normal(0, 1.0)))
    df = pd.DataFrame(rows, columns=["grp", "y"])

    result = _r.proc_varcomp_fit(df, "y", "grp")
    assert result is None  # print-only, no OUTPUT OUT=

    out = capsys.readouterr().out
    assert "The VARCOMP Procedure" in out
    assert "Variance Components Estimates" in out

    grp_est, grp_pct = _extract_estimate(out, "Var(grp)")
    err_est, err_pct = _extract_estimate(out, "Var(Error)")

    assert grp_est > 100  # true between-group variance is huge (spread of ~800)
    assert 0.0 < err_est < 5.0  # true within-group variance is ~1
    assert grp_pct > 90
    assert abs(grp_pct + err_pct - 100.0) < 1e-6


def test_varcomp_via_compiled_sas(capsys):
    """Same balanced-design scenario, but compiled through the real SAS
    pipeline (parser + codegen) rather than calling runtime directly."""
    rng = np.random.default_rng(1)
    lines = []
    group_means = {"A": 0.0, "B": 15.0, "C": 30.0}
    for g, mu in group_means.items():
        for _ in range(15):
            lines.append(f"{g} {mu + rng.normal(0, 1.0):.4f}")
    datalines = "\n".join(lines)

    src = f"""
    data one;
      input grp $ y;
      datalines;
    {datalines}
    ;
    run;
    proc varcomp data=one;
      class grp;
      model y = grp;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The VARCOMP Procedure" in out
    grp_est, grp_pct = _extract_estimate(out, "Var(grp)")
    assert grp_est > 20


# ---------------- unbalanced design, n0 adjustment ----------------
def test_varcomp_unbalanced_design_matches_hand_computation():
    """Small unbalanced example, hand-computed against the textbook one-way
    random-effects ANOVA method-of-moments formulas (the same n0 = (N -
    sum(n_i**2)/N) / (a - 1) adjustment real SAS VARCOMP's TYPE1 method
    uses for unbalanced designs)."""
    df = pd.DataFrame({
        "grp": ["A", "A", "A", "B", "B", "C", "C", "C", "C"],
        "y": [1.0, 2.0, 3.0, 10.0, 12.0, 20.0, 21.0, 19.0, 22.0],
    })

    # -- hand computation --
    groups = {g: df.loc[df["grp"] == g, "y"] for g in ["A", "B", "C"]}
    n_i = {g: len(v) for g, v in groups.items()}
    n = len(df)
    a = 3
    ybar = df["y"].mean()
    ssa = sum(n_i[g] * (v.mean() - ybar) ** 2 for g, v in groups.items())
    sst = ((df["y"] - ybar) ** 2).sum()
    sse = sst - ssa
    df_model = a - 1
    df_error = n - a
    msa = ssa / df_model
    mse = sse / df_error
    n0 = (n - sum(ni ** 2 for ni in n_i.values()) / n) / df_model
    expected_sigma2_error = mse
    expected_sigma2_group = max(0.0, (msa - mse) / n0)

    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _r.proc_varcomp_fit(df, "y", "grp")
    out = buf.getvalue()

    grp_est, grp_pct = _extract_estimate(out, "Var(grp)")
    err_est, err_pct = _extract_estimate(out, "Var(Error)")

    assert grp_est == pytest.approx(expected_sigma2_group, rel=1e-6)
    assert err_est == pytest.approx(expected_sigma2_error, rel=1e-6)
    assert abs(grp_pct + err_pct - 100.0) < 1e-6


# ---------------- essentially no between-group variation: clamped to 0 ----------------
def test_varcomp_no_between_group_variation_clamps_to_zero(capsys):
    """All groups drawn from the same distribution (no true group effect):
    the raw method-of-moments sigma2_group estimate can come out negative,
    and should be clamped to 0 in the printed table with a note."""
    rng = np.random.default_rng(7)
    rows = []
    for g in ["A", "B", "C", "D"]:
        for _ in range(10):
            rows.append((g, rng.normal(0, 1.0)))
    df = pd.DataFrame(rows, columns=["grp", "y"])

    _r.proc_varcomp_fit(df, "y", "grp")
    out = capsys.readouterr().out

    grp_est, grp_pct = _extract_estimate(out, "Var(grp)")
    assert grp_est == 0.0
    assert grp_pct == 0.0
    if "NOTE:" in out:
        assert "negative" in out


# ---------------- error paths ----------------
def test_varcomp_requires_class_statement():
    src = """
    data one;
      input grp $ y;
      datalines;
    A 1
    A 2
    B 5
    B 6
    ;
    run;
    proc varcomp data=one;
      model y = grp;
    run;
    """
    with pytest.raises(CodegenError, match="requires a CLASS statement"):
        run_sas(src)


def test_varcomp_model_righthand_must_match_class_variable():
    src = """
    data one;
      input grp $ other $ y;
      datalines;
    A x 1
    A x 2
    B y 5
    B y 6
    ;
    run;
    proc varcomp data=one;
      class grp;
      model y = other;
    run;
    """
    with pytest.raises(CodegenError, match="must match the CLASS variable"):
        run_sas(src)


def test_varcomp_rejects_multiple_class_variables():
    src = """
    data one;
      input grp $ grp2 $ y;
      datalines;
    A x 1
    A x 2
    B y 5
    B y 6
    ;
    run;
    proc varcomp data=one;
      class grp grp2;
      model y = grp;
    run;
    """
    with pytest.raises(CodegenError, match="multi-factor random-effects models"):
        run_sas(src)


def test_varcomp_rejects_method_reml():
    src = """
    data one;
      input grp $ y;
      datalines;
    A 1
    A 2
    B 5
    B 6
    ;
    run;
    proc varcomp data=one method=reml;
      class grp;
      model y = grp;
    run;
    """
    with pytest.raises(CodegenError, match="METHOD=REML"):
        run_sas(src)

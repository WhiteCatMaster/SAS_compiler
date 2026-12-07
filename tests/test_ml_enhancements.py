"""Tests for enhanced options added to HPSPLIT, HPFOREST, HPNEURAL."""
import math
import pytest
import pandas as pd
import numpy as np

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def _binary_df(n=80, seed=0):
    rng = np.random.default_rng(seed)
    x1 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(4, 1, n // 2)])
    x2 = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(4, 1, n // 2)])
    return pd.DataFrame({"x1": x1, "x2": x2,
                          "grp": ["A"] * (n // 2) + ["B"] * (n // 2)})


def _reg_df(n=80, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 3 * x + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x": x, "y": y})


# ---------------------------------------------------------------------------
# HPSPLIT enhanced options
# ---------------------------------------------------------------------------

def test_hpsplit_criterion_entropy():
    df = _binary_df()
    result = _r.proc_hpsplit_fit(df, "grp", ["x1", "x2"], criterion="entropy")
    assert "_INTO_" in result.columns


def test_hpsplit_minleafsize_limits_tree():
    df = _binary_df()
    result = _r.proc_hpsplit_fit(df, "grp", ["x1", "x2"], minleafsize=20)
    assert "_INTO_" in result.columns


def test_hpsplit_minnodes_accepted():
    df = _binary_df()
    result = _r.proc_hpsplit_fit(df, "grp", ["x1", "x2"], minnodes=10)
    assert "_INTO_" in result.columns


def test_hpsplit_criterion_accepted_via_sas():
    sas_code = """
        data src;
            input x1 x2 grp $;
            datalines;
        -2 -2 A
        -1 -1 A
         0  0 A
         5  5 B
         6  6 B
         7  7 B
        ;
        proc hpsplit data=src criterion=entropy minleafsize=1;
            class grp;
            model grp = x1 x2;
            output out=scored;
        run;
    """
    expanded = MacroProcessor().expand(sas_code)
    code = generate(parse(expanded))
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    assert "_INTO_" in g["_DS"]["scored"].columns


def test_hpsplit_regression_criterion_accepted():
    df = _reg_df()
    result = _r.proc_hpsplit_fit(df, "y", ["x"], mode="regression")
    assert "_PREDICTED_" in result.columns


# ---------------------------------------------------------------------------
# HPFOREST enhanced options
# ---------------------------------------------------------------------------

def test_hpforest_vars_to_try_accepted():
    df = _binary_df()
    result = _r.proc_hpforest_fit(df, "grp", ["x1", "x2"],
                                   n_estimators=50, vars_to_try=1)
    assert "_INTO_" in result.columns


def test_hpforest_leafsize_accepted():
    df = _binary_df()
    result = _r.proc_hpforest_fit(df, "grp", ["x1", "x2"],
                                   n_estimators=50, leafsize=5)
    assert "_INTO_" in result.columns


def test_hpforest_oob_prints_oob_score(capsys):
    df = _binary_df()
    _r.proc_hpforest_fit(df, "grp", ["x1", "x2"], n_estimators=100, oob=True)
    out = capsys.readouterr().out
    assert "Out-of-Bag" in out or "OOB" in out


def test_hpforest_oob_via_sas(capsys):
    sas_code = """
        data src;
            input x1 x2 grp $;
            datalines;
        -2 -2 A
        -1 -1 A
         0  0 A
        -2  0 A
         0 -2 A
         5  5 B
         6  6 B
         7  7 B
         5  7 B
         7  5 B
        ;
        proc hpforest data=src ntrees=100 oob=1;
            class grp;
            model grp = x1 x2;
        run;
    """
    code = generate(parse(MacroProcessor().expand(sas_code)))
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "Out-of-Bag" in out or "OOB" in out


def test_hpforest_maxtrees_alias():
    sas_code = """
        data src;
            input x1 grp $;
            datalines;
        -2 A
        -1 A
         0 A
         5 B
         6 B
         7 B
        ;
        proc hpforest data=src maxtrees=30;
            class grp;
            model grp = x1;
        run;
    """
    code = generate(parse(MacroProcessor().expand(sas_code)))
    g = {}
    exec(compile(code, "<test>", "exec"), g)


# ---------------------------------------------------------------------------
# HPNEURAL enhanced options
# ---------------------------------------------------------------------------

def test_hpneural_learningrate_accepted():
    df = _binary_df()
    result = _r.proc_hpneural_fit(df, "grp", ["x1", "x2"],
                                   learning_rate=0.01)
    assert "_INTO_" in result.columns


def test_hpneural_maxiter_param():
    df = _binary_df()
    result = _r.proc_hpneural_fit(df, "grp", ["x1", "x2"],
                                   maxiter=200)
    assert "_INTO_" in result.columns


def test_hpneural_activation_relu():
    df = _binary_df()
    result = _r.proc_hpneural_fit(df, "grp", ["x1", "x2"],
                                   hidden=10, activation="relu")
    assert "_INTO_" in result.columns


def test_hpneural_solver_sgd_regression():
    df = _reg_df()
    result = _r.proc_hpneural_fit(df, "y", ["x"], mode="regression",
                                   hidden=5, solver="sgd",
                                   learning_rate=0.01, maxiter=500)
    assert "_PREDICTED_" in result.columns


def test_hpneural_train_stmt_via_sas():
    sas_code = """
        data src;
            input x1 x2 grp $;
            datalines;
        -2 -2 A
        -1 -1 A
         0  0 A
         5  5 B
         6  6 B
         7  7 B
        ;
        proc hpneural data=src;
            class grp;
            model grp = x1 x2;
            hidden 5;
            train learningrate=0.005 maxiter=300;
            output out=scored;
        run;
    """
    code = generate(parse(MacroProcessor().expand(sas_code)))
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    assert "_INTO_" in g["_DS"]["scored"].columns

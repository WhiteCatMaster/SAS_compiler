"""Tests for PROC ASSESS (model assessment: ROC, Gains, Lift, K-S)."""
import re
import pytest
import pandas as pd
import numpy as np

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def _scored_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y_bin = rng.integers(0, 2, n)
    p = np.clip(y_bin * 0.6 + rng.normal(0.2, 0.15, n), 0.01, 0.99)
    return pd.DataFrame({"y": y_bin.astype(str), "p_y": p})


# ---------------------------------------------------------------------------
# Direct runtime tests
# ---------------------------------------------------------------------------

def test_assess_prints_header(capsys):
    _r.proc_assess(_scored_df(), response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    assert "ASSESS Procedure" in out


def test_assess_prints_auc(capsys):
    _r.proc_assess(_scored_df(), response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    assert "AUC" in out


def test_assess_auc_above_random(capsys):
    _r.proc_assess(_scored_df(), response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    m = re.search(r"AUC.*?(0\.\d+)", out)
    assert m is not None
    assert float(m.group(1)) > 0.5


def test_assess_prints_ks_statistic(capsys):
    _r.proc_assess(_scored_df(), response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    assert "Kolmogorov" in out or "K-S" in out


def test_assess_prints_gains_table(capsys):
    _r.proc_assess(_scored_df(), response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    assert "Gains" in out or "Lift" in out


def test_assess_handles_single_class_gracefully(capsys):
    df = pd.DataFrame({"y": ["1"] * 50, "p_y": np.linspace(0, 1, 50)})
    _r.proc_assess(df, response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    assert "one class" in out.lower() or "NOTE" in out


def test_assess_custom_event_value(capsys):
    df = _scored_df()
    df["y"] = df["y"].map({"0": "No", "1": "Yes"})
    _r.proc_assess(df, response="y", prob_col="p_y", event="Yes")
    out = capsys.readouterr().out
    assert "Yes" in out


def test_assess_gini_printed(capsys):
    _r.proc_assess(_scored_df(), response="y", prob_col="p_y", event="1")
    out = capsys.readouterr().out
    assert "Gini" in out


# ---------------------------------------------------------------------------
# Full compile pipeline
# ---------------------------------------------------------------------------

def test_assess_via_full_pipeline(capsys):
    sas_code = """
        data scored_ds;
            input y $ p_y;
            datalines;
        1 0.9
        1 0.8
        1 0.7
        0 0.3
        0 0.2
        0 0.1
        1 0.85
        0 0.15
        ;
        proc assess data=scored_ds event='1';
            var p_y;
            response y;
        run;
    """
    expanded = MacroProcessor().expand(sas_code)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "ASSESS" in out


def test_assess_compact_proc_options(capsys):
    sas_code = """
        data scored_ds;
            input y $ p_y;
            datalines;
        1 0.9
        1 0.8
        0 0.3
        0 0.2
        1 0.75
        0 0.25
        ;
        proc assess data=scored_ds response=y event='1' var=p_y;
        run;
    """
    expanded = MacroProcessor().expand(sas_code)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "AUC" in out


def test_assess_requires_var_col():
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand("""
            proc assess data=x;
                response y;
            run;
        """)))


def test_assess_requires_response_col():
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand("""
            proc assess data=x;
                var p_y;
            run;
        """)))

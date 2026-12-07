"""Tests for PROC HPLOGISTIC, PROC HPBIN WoE, PROC STDIZE OUTSTAT=, and
probability output columns from HPSPLIT/HPFOREST/HPNEURAL."""
import pandas as pd
import numpy as np
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


# ---------------------------------------------------------------------------
# Shared helper data
# ---------------------------------------------------------------------------

def _binary_df(n=80):
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (0.5 * x1 - 0.3 * x2 + rng.normal(0, 0.5, n) > 0).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


# ---------------------------------------------------------------------------
# PROC HPLOGISTIC — runtime
# ---------------------------------------------------------------------------

def test_hplogistic_returns_dataframe(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"])
    assert isinstance(result, pd.DataFrame)


def test_hplogistic_adds_p_column(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"])
    # event defaults to highest numeric level = 1
    assert "P_1" in result.columns


def test_hplogistic_adds_yhat_column(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"])
    assert "_YHAT_" in result.columns
    assert set(result["_YHAT_"].unique()).issubset({0, 1})


def test_hplogistic_p_values_in_01(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"])
    assert result["P_1"].between(0, 1).all()


def test_hplogistic_prints_header(capsys):
    df = _binary_df()
    _r.proc_hplogistic_fit(df, "y", ["x1", "x2"])
    out = capsys.readouterr().out
    assert "HPLOGISTIC" in out


def test_hplogistic_prints_response_profile(capsys):
    df = _binary_df()
    _r.proc_hplogistic_fit(df, "y", ["x1", "x2"])
    out = capsys.readouterr().out
    assert "Response Profile" in out


def test_hplogistic_custom_event(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"], event="0")
    assert "P_0" in result.columns


def test_hplogistic_custom_out_pred_col(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"], out_pred_col="prob_y")
    assert "prob_y" in result.columns


def test_hplogistic_selection_stepwise(capsys):
    df = _binary_df()
    result = _r.proc_hplogistic_fit(df, "y", ["x1", "x2"], selection="stepwise")
    assert isinstance(result, pd.DataFrame)


def test_hplogistic_via_pipeline(capsys):
    sas = """
        data logit_ds;
            input y x1 x2;
            datalines;
        1  1.2  0.5
        0 -0.9  1.1
        1  0.8 -0.3
        0 -1.1  0.7
        1  1.5  0.2
        0 -0.6  0.9
        1  0.7 -0.5
        0 -1.3  0.4
        1  1.1  0.1
        0 -0.8  0.6
        ;
        proc hplogistic data=logit_ds;
            class y;
            model y = x1 x2;
            output out=scored p=p_y;
        run;
    """
    prog = parse(MacroProcessor().expand(sas))
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "HPLOGISTIC" in out
    assert "scored" in g["_DS"]
    assert "p_y" in g["_DS"]["scored"].columns


def test_hplogistic_requires_model(capsys):
    sas = """
        proc hplogistic data=ds;
            class y;
        run;
    """
    with pytest.raises(CodegenError, match="MODEL"):
        generate(parse(MacroProcessor().expand(sas)))


def test_hplogistic_selection_statement(capsys):
    sas = """
        data s;
            input y x1 x2;
            datalines;
        1  1.0  0.5
        0 -1.0  1.0
        1  0.8 -0.3
        0 -0.8  0.7
        1  1.2  0.1
        0 -0.5  0.9
        1  0.9 -0.4
        0 -1.1  0.5
        1  1.3  0.2
        0 -0.7  0.8
        ;
        proc hplogistic data=s;
            class y;
            model y = x1 x2;
            selection method=backward;
        run;
    """
    prog = parse(MacroProcessor().expand(sas))
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "HPLOGISTIC" in out


# ---------------------------------------------------------------------------
# PROC HPBIN METHOD=WOE — runtime
# ---------------------------------------------------------------------------

def _woe_df(n=200):
    rng = np.random.default_rng(7)
    x = rng.normal(size=n)
    y = (x + rng.normal(0, 0.5, n) > 0).astype(int).astype(str)
    return pd.DataFrame({"y": y, "x": x})


def test_hpbin_woe_adds_woe_column(capsys):
    df = _woe_df()
    result = _r.proc_hpbin_fit(df, ["x"], numbin=5, method="woe", target="y", event="1")
    assert "x_woe" in result.columns


def test_hpbin_woe_adds_bin_column(capsys):
    df = _woe_df()
    result = _r.proc_hpbin_fit(df, ["x"], numbin=5, method="woe", target="y", event="1")
    assert "x_bin" in result.columns


def test_hpbin_woe_prints_iv(capsys):
    df = _woe_df()
    _r.proc_hpbin_fit(df, ["x"], numbin=5, method="woe", target="y", event="1")
    out = capsys.readouterr().out
    assert "IV=" in out


def test_hpbin_woe_prints_woe_column(capsys):
    df = _woe_df()
    _r.proc_hpbin_fit(df, ["x"], numbin=5, method="woe", target="y", event="1")
    out = capsys.readouterr().out
    assert "WoE" in out


def test_hpbin_woe_via_pipeline(capsys):
    sas = """
        data bin_ds;
            input y $ x;
            datalines;
        1  1.5
        0 -1.2
        1  0.8
        0 -0.9
        1  1.1
        0 -1.0
        1  0.7
        0 -0.8
        1  1.3
        0 -1.1
        ;
        proc hpbin data=bin_ds out=binned numbin=4 method=woe target=y event='1';
            var x;
        run;
    """
    prog = parse(MacroProcessor().expand(sas))
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "HPBIN" in out
    assert "binned" in g["_DS"]


def test_hpbin_woe_requires_target(capsys):
    sas = """
        proc hpbin data=ds method=woe numbin=5;
            var x;
        run;
    """
    with pytest.raises(CodegenError, match="TARGET"):
        generate(parse(MacroProcessor().expand(sas)))


# ---------------------------------------------------------------------------
# PROC STDIZE OUTSTAT= — runtime
# ---------------------------------------------------------------------------

def test_stdize_outstat_returns_tuple(capsys):
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0], "x2": [10.0, 20.0, 30.0, 40.0]})
    result = _r.proc_stdize(df, ["x1", "x2"], outstat=True)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_stdize_outstat_transformed_df(capsys):
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0], "x2": [10.0, 20.0, 30.0, 40.0]})
    result_df, _ = _r.proc_stdize(df, ["x1", "x2"], outstat=True)
    assert isinstance(result_df, pd.DataFrame)
    # Standardized x1 mean ~ 0
    assert abs(result_df["x1"].mean()) < 1e-10


def test_stdize_outstat_stats_columns(capsys):
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0], "x2": [10.0, 20.0, 30.0, 40.0]})
    _, stats = _r.proc_stdize(df, ["x1", "x2"], outstat=True)
    assert "_NAME_" in stats.columns
    assert "_MEAN_" in stats.columns
    assert "_STD_" in stats.columns
    assert "_MIN_" in stats.columns
    assert "_MAX_" in stats.columns


def test_stdize_outstat_correct_values(capsys):
    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0]})
    _, stats = _r.proc_stdize(df, ["x1"], outstat=True)
    row = stats[stats["_NAME_"] == "x1"].iloc[0]
    assert abs(row["_MEAN_"] - 2.5) < 1e-10
    assert abs(row["_MIN_"] - 1.0) < 1e-10
    assert abs(row["_MAX_"] - 4.0) < 1e-10


def test_stdize_outstat_via_pipeline(capsys):
    sas = """
        data norm_input;
            input x1 x2;
            datalines;
        1 10
        2 20
        3 30
        4 40
        ;
        proc stdize data=norm_input out=normed outstat=norm_stats method=std;
            var x1 x2;
        run;
    """
    prog = parse(MacroProcessor().expand(sas))
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    assert "normed" in g["_DS"]
    assert "norm_stats" in g["_DS"]
    assert "_NAME_" in g["_DS"]["norm_stats"].columns


# ---------------------------------------------------------------------------
# Probability columns from HPSPLIT/HPFOREST/HPNEURAL
# ---------------------------------------------------------------------------

def _cls_df(n=60):
    rng = np.random.default_rng(13)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x1 > 0).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_hpsplit_adds_probability_columns(capsys):
    df = _cls_df()
    result = _r.proc_hpsplit_fit(df, "y", ["x1", "x2"], mode="classification")
    assert "P_0" in result.columns
    assert "P_1" in result.columns
    assert result["P_0"].between(0, 1).all()
    assert result["P_1"].between(0, 1).all()


def test_hpsplit_probabilities_sum_to_one(capsys):
    df = _cls_df()
    result = _r.proc_hpsplit_fit(df, "y", ["x1", "x2"], mode="classification")
    total = (result["P_0"] + result["P_1"]).round(10)
    assert (total == 1.0).all()


def test_hpforest_adds_probability_columns(capsys):
    df = _cls_df()
    result = _r.proc_hpforest_fit(df, "y", ["x1", "x2"], mode="classification")
    assert "P_0" in result.columns
    assert "P_1" in result.columns


def test_hpforest_probabilities_sum_to_one(capsys):
    df = _cls_df()
    result = _r.proc_hpforest_fit(df, "y", ["x1", "x2"], mode="classification")
    total = (result["P_0"] + result["P_1"]).round(10)
    assert (total == 1.0).all()


def test_hpneural_adds_probability_columns(capsys):
    df = _cls_df()
    result = _r.proc_hpneural_fit(df, "y", ["x1", "x2"], mode="classification")
    assert "P_0" in result.columns
    assert "P_1" in result.columns


def test_hpneural_probabilities_sum_to_one(capsys):
    df = _cls_df()
    result = _r.proc_hpneural_fit(df, "y", ["x1", "x2"], mode="classification")
    total = (result["P_0"] + result["P_1"]).round(10)
    assert (total == 1.0).all()


def test_hpsplit_prob_columns_match_into(capsys):
    """P_<event> should be high when _INTO_ predicts the event."""
    df = _cls_df()
    result = _r.proc_hpsplit_fit(df, "y", ["x1", "x2"], mode="classification")
    for _, row in result.iterrows():
        pred = int(row["_INTO_"])
        p_pred = row[f"P_{pred}"]
        p_other = 1.0 - p_pred
        assert p_pred >= p_other - 1e-9


def test_pipeline_hpsplit_then_assess(capsys):
    """E2E: HPSPLIT produces P_1 → ASSESS consumes it."""
    sas = """
        data train;
            input y x1 x2;
            datalines;
        1  1.5  0.3
        0 -1.2  0.8
        1  0.9 -0.4
        0 -0.8  0.6
        1  1.3  0.2
        0 -1.0  0.7
        1  0.8 -0.6
        0 -0.9  0.5
        1  1.1  0.1
        0 -0.7  0.9
        ;
        proc hpsplit data=train;
            class y;
            model y = x1 x2;
            output out=scored;
        run;
        proc assess data=scored event='1';
            var P_1;
            response y;
        run;
    """
    prog = parse(MacroProcessor().expand(sas))
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    out = capsys.readouterr().out
    assert "HPSPLIT" in out
    assert "ASSESS" in out

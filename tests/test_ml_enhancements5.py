"""Tests for: HPKDE, SCORECARD, LOGISTIC ROCOUT=, CROSSVALIDATE,
HPSPLIT/HPFOREST/GRADBOOST SCOREDATA=, HPNEURAL multi-layer,
QUANTREG multiple quantiles, GLMSELECT NFOLDS=."""
import pytest
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate


def _run(code):
    expanded = MacroProcessor().expand(code)
    ast = parse(expanded)
    g = {}
    exec(generate(ast), g)
    return g["_DS"]


# ── PROC HPKDE ─────────────────────────────────────────────────────────────

HPKDE_SAS = """
data nums;
  input x;
  datalines;
1
2
3
4
5
6
7
8
9
10
;
run;

proc hpkde data=nums ngrid=50;
  var x;
  output out=densout;
run;
"""


def test_hpkde_returns_dataframe():
    ds = _run(HPKDE_SAS)
    assert "densout" in ds


def test_hpkde_has_var_col():
    ds = _run(HPKDE_SAS)
    assert "_VAR_" in ds["densout"].columns


def test_hpkde_has_value_col():
    ds = _run(HPKDE_SAS)
    assert "_VALUE_" in ds["densout"].columns


def test_hpkde_has_density_col():
    ds = _run(HPKDE_SAS)
    assert "_DENSITY_" in ds["densout"].columns


def test_hpkde_ngrid_rows():
    ds = _run(HPKDE_SAS)
    assert len(ds["densout"]) == 50


def test_hpkde_density_positive():
    ds = _run(HPKDE_SAS)
    assert (ds["densout"]["_DENSITY_"] >= 0).all()


def test_hpkde_multiple_vars():
    SAS = """
data nums;
  input x y;
  datalines;
1 2
2 3
3 4
4 5
5 6
6 7
7 8
8 9
;
run;

proc hpkde data=nums ngrid=20;
  var x y;
  output out=d2;
run;
"""
    ds = _run(SAS)
    assert len(ds["d2"]) == 40  # 20 per variable
    assert set(ds["d2"]["_VAR_"]) == {"x", "y"}


# ── PROC SCORECARD ─────────────────────────────────────────────────────────

SCORECARD_SAS = """
data binned;
  input woe_age woe_income y;
  datalines;
 0.5  0.3 0
-0.5 -0.3 1
 0.5  0.3 0
-0.5 -0.3 1
 0.3  0.1 0
-0.3 -0.1 1
 0.4  0.2 0
-0.4 -0.2 1
;
run;

proc scorecard data=binned pdo=20 odds=1 points=600;
  model y = woe_age woe_income;
  output out=scored;
run;
"""


def test_scorecard_returns_dataset():
    ds = _run(SCORECARD_SAS)
    assert "scored" in ds


def test_scorecard_has_score_col():
    ds = _run(SCORECARD_SAS)
    assert "_SCORE_" in ds["scored"].columns


def test_scorecard_score_is_numeric():
    ds = _run(SCORECARD_SAS)
    import pandas as pd
    assert pd.to_numeric(ds["scored"]["_SCORE_"], errors="coerce").notna().all()


def test_scorecard_score_statement_pdo():
    SAS = """
data binned;
  input woe_x y;
  datalines;
 0.5 0
-0.5 1
 0.4 0
-0.4 1
 0.3 0
-0.3 1
 0.2 0
-0.2 1
;
run;

proc scorecard data=binned;
  model y = woe_x;
  score pdo=40 odds=2 points=500;
  output out=sc2;
run;
"""
    ds = _run(SAS)
    assert "sc2" in ds
    assert "_SCORE_" in ds["sc2"].columns


def test_scorecard_prints_header():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(SCORECARD_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "SCORECARD" in out or "Scorecard" in out


# ── PROC LOGISTIC ROCOUT= ──────────────────────────────────────────────────

LOGISTIC_ROCOUT_SAS = """
data logdata;
  input x1 x2 y;
  datalines;
1 0 0
2 1 1
3 0 0
4 1 1
5 0 0
6 1 1
7 0 1
8 1 0
;
run;

proc logistic data=logdata rocout=roc_ds;
  model y = x1 x2;
  output out=scored p=prob_y;
run;
"""


def test_logistic_rocout_creates_dataset():
    ds = _run(LOGISTIC_ROCOUT_SAS)
    assert "roc_ds" in ds


def test_logistic_rocout_has_sensitivity():
    ds = _run(LOGISTIC_ROCOUT_SAS)
    assert "_SENSIT_" in ds["roc_ds"].columns


def test_logistic_rocout_has_1mspec():
    ds = _run(LOGISTIC_ROCOUT_SAS)
    assert "_1MSPEC_" in ds["roc_ds"].columns


def test_logistic_rocout_has_prob():
    ds = _run(LOGISTIC_ROCOUT_SAS)
    assert "_PROB_" in ds["roc_ds"].columns


def test_logistic_rocout_has_c_stat():
    ds = _run(LOGISTIC_ROCOUT_SAS)
    assert "_C_" in ds["roc_ds"].columns
    # AUC between 0 and 1
    assert (ds["roc_ds"]["_C_"].between(0, 1)).all()


# ── CROSSVALIDATE option ───────────────────────────────────────────────────

HPSPLIT_CV_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
6 7 0
8 9 1
1 1 0
3 3 1
5 5 0
7 7 1
;
run;

proc hpsplit data=train crossvalidate=3;
  class y;
  model y = x1 x2;
run;
"""


def test_hpsplit_crossvalidate_runs():
    _run(HPSPLIT_CV_SAS)


def test_hpsplit_crossvalidate_prints_cv():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(HPSPLIT_CV_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "CV" in out or "Cross" in out


HPFOREST_CV_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
6 7 0
8 9 1
1 1 0
3 3 1
5 5 0
7 7 1
;
run;

proc hpforest data=train ntrees=5 crossvalidate=3;
  class y;
  model y = x1 x2;
run;
"""


def test_hpforest_crossvalidate_runs():
    _run(HPFOREST_CV_SAS)


GRADBOOST_CV_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
6 7 0
8 9 1
1 1 0
3 3 1
5 5 0
7 7 1
;
run;

proc gradboost data=train ntrees=5 crossvalidate=3;
  class y;
  model y = x1 x2;
run;
"""


def test_gradboost_crossvalidate_runs():
    _run(GRADBOOST_CV_SAS)


# ── SCOREDATA= ─────────────────────────────────────────────────────────────

HPSPLIT_SCOREDATA_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
;
run;

data test;
  input x1 x2;
  datalines;
1 1
4 4
7 7
;
run;

proc hpsplit data=train scoredata=test scoreout=scored_test;
  class y;
  model y = x1 x2;
run;
"""


def test_hpsplit_scoredata_creates_dataset():
    ds = _run(HPSPLIT_SCOREDATA_SAS)
    assert "scored_test" in ds


def test_hpsplit_scoredata_has_into():
    ds = _run(HPSPLIT_SCOREDATA_SAS)
    assert "_INTO_" in ds["scored_test"].columns


def test_hpsplit_scoredata_rows_match_test():
    ds = _run(HPSPLIT_SCOREDATA_SAS)
    assert len(ds["scored_test"]) == 3


GRADBOOST_SCOREDATA_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
;
run;

data test;
  input x1 x2;
  datalines;
1 1
4 4
;
run;

proc gradboost data=train ntrees=5 scoredata=test scoreout=gb_scored;
  class y;
  model y = x1 x2;
run;
"""


def test_gradboost_scoredata_creates_dataset():
    ds = _run(GRADBOOST_SCOREDATA_SAS)
    assert "gb_scored" in ds


# ── HPNEURAL multi-layer architecture ─────────────────────────────────────

HPNEURAL_MULTILAYER_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
6 7 0
8 9 1
;
run;

proc hpneural data=train;
  class y;
  model y = x1 x2;
  hidden=10 5;
run;
"""


def test_hpneural_multilayer_runs():
    # HIDDEN= with space-separated list → multi-layer MLP
    SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
6 7 0
8 9 1
;
run;

proc hpneural data=train hidden=10 5;
  class y;
  model y = x1 x2;
run;
"""
    _run(SAS)


# ── QUANTREG multiple quantiles ────────────────────────────────────────────

QUANTREG_MULTI_SAS = """
data regdata;
  input x y;
  datalines;
1 2
2 4
3 5
4 7
5 9
6 10
7 12
8 14
9 16
10 19
;
run;

proc quantreg data=regdata quantile=0.25 0.5 0.75;
  model y = x;
run;
"""


def test_quantreg_multi_runs():
    _run(QUANTREG_MULTI_SAS)


def test_quantreg_multi_prints_all_quantiles():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(QUANTREG_MULTI_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "0.2500" in out or "0.25" in out
    assert "0.5000" in out or "0.50" in out
    assert "0.7500" in out or "0.75" in out


# ── GLMSELECT NFOLDS= ──────────────────────────────────────────────────────

GLMSELECT_NFOLDS_SAS = """
data reg;
  input x1 x2 y;
  datalines;
1 2 3
2 3 5
3 4 7
4 5 9
5 6 11
6 7 13
7 8 15
8 9 17
9 10 19
10 11 21
;
run;

proc glmselect data=reg nfolds=3;
  model y = x1 x2 / selection=lasso;
run;
"""


def test_glmselect_nfolds_runs():
    _run(GLMSELECT_NFOLDS_SAS)


def test_glmselect_nfolds_prints_cv_r2():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(GLMSELECT_NFOLDS_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "Cross-Validation" in out or "CV" in out


# ── PROC ADAPTIVEREG ────────────────────────────────────────────────────────

ADAPTIVEREG_SAS = """
data regdat;
  input x1 x2 y;
  datalines;
1 2  3.5
2 3  5.1
3 4  7.0
4 5  9.2
5 6 11.1
6 7 13.3
7 8 15.0
8 9 17.2
9 10 19.4
10 11 21.0
;
run;

proc adaptivereg data=regdat degree=1 nk=10;
  model y = x1 x2;
  output out=ar_out p=p_y;
run;
"""


def test_adaptivereg_runs():
    _run(ADAPTIVEREG_SAS)


def test_adaptivereg_output_dataset():
    ds = _run(ADAPTIVEREG_SAS)
    assert "ar_out" in ds


def test_adaptivereg_predicted_col():
    ds = _run(ADAPTIVEREG_SAS)
    assert "p_y" in ds["ar_out"].columns


def test_adaptivereg_prints_rsquare():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(ADAPTIVEREG_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "R-Square" in out or "ADAPTIVEREG" in out


def test_adaptivereg_degree2():
    SAS = """
data regdat;
  input x1 x2 y;
  datalines;
1 2  3.5
2 3  5.1
3 4  7.0
4 5  9.2
5 6 11.1
6 7 13.3
7 8 15.0
8 9 17.2
;
run;

proc adaptivereg data=regdat degree=2 nk=15;
  model y = x1 x2;
run;
"""
    _run(SAS)


# ── PROC PLM ───────────────────────────────────────────────────────────────

PLM_STORE_SCORE_SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
6 7 0
8 9 1
;
run;

data test;
  input x1 x2;
  datalines;
1 1
4 4
7 7
;
run;

proc hpforest data=train ntrees=5 store=mymodel;
  class y;
  model y = x1 x2;
run;

proc plm restore=mymodel;
  score data=test out=plm_scored predicted=p_hat;
run;
"""


def test_plm_creates_output():
    ds = _run(PLM_STORE_SCORE_SAS)
    assert "plm_scored" in ds


def test_plm_has_predicted_col():
    ds = _run(PLM_STORE_SCORE_SAS)
    assert "p_hat" in ds["plm_scored"].columns


def test_plm_rows_match_test():
    ds = _run(PLM_STORE_SCORE_SAS)
    assert len(ds["plm_scored"]) == 3


def test_plm_hpsplit_store():
    SAS = """
data train;
  input x1 x2 y;
  datalines;
1 2 0
3 4 1
5 6 0
7 8 1
2 3 0
4 5 1
;
run;

data test;
  input x1 x2;
  datalines;
2 2
5 5
;
run;

proc hpsplit data=train store=splitmodel;
  class y;
  model y = x1 x2;
run;

proc plm restore=splitmodel;
  score data=test out=split_scored;
run;
"""
    ds = _run(SAS)
    assert "split_scored" in ds
    assert "_PREDICTED_" in ds["split_scored"].columns

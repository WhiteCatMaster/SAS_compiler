"""Tests for: OUTVARIMP= (HPSPLIT/HPFOREST/GRADBOOST), GLMSELECT RIDGE/OUTEST=,
HPLOGISTIC ODDSRATIO."""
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


# ── HPSPLIT OUTVARIMP= ─────────────────────────────────────────────────────

HPSPLIT_VARIMP_SAS = """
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

proc hpsplit data=train outvarimp=vimp;
  class y;
  model y = x1 x2;
run;
"""


def test_hpsplit_outvarimp_creates_dataset():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert "vimp" in ds


def test_hpsplit_outvarimp_has_name_col():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert "_NAME_" in ds["vimp"].columns


def test_hpsplit_outvarimp_has_importance_col():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert "_IMPORTANCE_" in ds["vimp"].columns


def test_hpsplit_outvarimp_has_relative_col():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert "_RELATIVE_IMPORTANCE_" in ds["vimp"].columns


def test_hpsplit_outvarimp_has_rank_col():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert "_RANK_" in ds["vimp"].columns


def test_hpsplit_outvarimp_rows_equal_vars():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert len(ds["vimp"]) == 2  # x1, x2


def test_hpsplit_outvarimp_rank_starts_at_one():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert ds["vimp"]["_RANK_"].min() == 1


def test_hpsplit_outvarimp_importance_nonneg():
    ds = _run(HPSPLIT_VARIMP_SAS)
    assert (ds["vimp"]["_IMPORTANCE_"] >= 0).all()


# ── HPFOREST OUTVARIMP= ────────────────────────────────────────────────────

HPFOREST_VARIMP_SAS = """
data train;
  input x1 x2 x3 y;
  datalines;
1 2 3 0
3 4 1 1
5 6 2 0
7 8 4 1
2 3 1 0
4 5 3 1
6 7 2 0
8 9 5 1
;
run;

proc hpforest data=train ntrees=10 outvarimp=fvimp;
  class y;
  model y = x1 x2 x3;
run;
"""


def test_hpforest_outvarimp_creates_dataset():
    ds = _run(HPFOREST_VARIMP_SAS)
    assert "fvimp" in ds


def test_hpforest_outvarimp_rows_equal_vars():
    ds = _run(HPFOREST_VARIMP_SAS)
    assert len(ds["fvimp"]) == 3  # x1, x2, x3


def test_hpforest_outvarimp_relative_sum_100():
    ds = _run(HPFOREST_VARIMP_SAS)
    total = ds["fvimp"]["_RELATIVE_IMPORTANCE_"].sum()
    assert abs(total - 100.0) < 1.0


def test_hpforest_outvarimp_ranked_desc():
    ds = _run(HPFOREST_VARIMP_SAS)
    imp = ds["fvimp"].sort_values("_RANK_")["_IMPORTANCE_"].values
    assert all(imp[i] >= imp[i + 1] for i in range(len(imp) - 1))


# ── GRADBOOST OUTVARIMP= ───────────────────────────────────────────────────

GRADBOOST_VARIMP_SAS = """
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

proc gradboost data=train ntrees=10 outvarimp=gvimp;
  class y;
  model y = x1 x2;
run;
"""


def test_gradboost_outvarimp_creates_dataset():
    ds = _run(GRADBOOST_VARIMP_SAS)
    assert "gvimp" in ds


def test_gradboost_outvarimp_has_name_col():
    ds = _run(GRADBOOST_VARIMP_SAS)
    assert "_NAME_" in ds["gvimp"].columns


def test_gradboost_outvarimp_rows_equal_vars():
    ds = _run(GRADBOOST_VARIMP_SAS)
    assert len(ds["gvimp"]) == 2  # x1, x2


def test_gradboost_outvarimp_importance_nonneg():
    ds = _run(GRADBOOST_VARIMP_SAS)
    assert (ds["gvimp"]["_IMPORTANCE_"] >= 0).all()


# ── GLMSELECT SELECTION=RIDGE ──────────────────────────────────────────────

GLMSELECT_RIDGE_SAS = """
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
;
run;

proc glmselect data=reg;
  model y = x1 x2 / selection=ridge;
run;
"""


def test_glmselect_ridge_runs():
    # Should not raise
    _run(GLMSELECT_RIDGE_SAS)


def test_glmselect_ridge_no_coeffs_zeroed():
    """Ridge does not zero out coefficients."""
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(GLMSELECT_RIDGE_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "Eliminated" not in out


# ── GLMSELECT OUTEST= ──────────────────────────────────────────────────────

GLMSELECT_OUTEST_SAS = """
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
;
run;

proc glmselect data=reg outest=coefs;
  model y = x1 x2 / selection=lasso;
run;
"""


def test_glmselect_outest_creates_dataset():
    ds = _run(GLMSELECT_OUTEST_SAS)
    assert "coefs" in ds


def test_glmselect_outest_has_parameter_col():
    ds = _run(GLMSELECT_OUTEST_SAS)
    assert "Parameter" in ds["coefs"].columns


def test_glmselect_outest_has_estimate_col():
    ds = _run(GLMSELECT_OUTEST_SAS)
    assert "Estimate" in ds["coefs"].columns


def test_glmselect_outest_has_status_col():
    ds = _run(GLMSELECT_OUTEST_SAS)
    assert "Status" in ds["coefs"].columns


def test_glmselect_outest_rows_equal_vars():
    ds = _run(GLMSELECT_OUTEST_SAS)
    assert len(ds["coefs"]) == 2  # x1, x2


GLMSELECT_RIDGE_OUTEST_SAS = """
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
;
run;

proc glmselect data=reg outest=rcoefs;
  model y = x1 x2 / selection=ridge;
run;
"""


def test_glmselect_ridge_outest_all_selected():
    ds = _run(GLMSELECT_RIDGE_OUTEST_SAS)
    assert (ds["rcoefs"]["Status"] == "Selected").all()


# ── HPLOGISTIC ODDSRATIO statement ────────────────────────────────────────

HPLOGISTIC_OR_SAS = """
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

proc hplogistic data=logdata;
  class y;
  model y = x1 x2;
  oddsratio;
run;
"""


def test_hplogistic_oddsratio_runs():
    # Should not raise
    _run(HPLOGISTIC_OR_SAS)


def test_hplogistic_oddsratio_prints_or_table():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(HPLOGISTIC_OR_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "Odds Ratio" in out


def test_hplogistic_oddsratio_has_confidence_limits():
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(HPLOGISTIC_OR_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    assert "Confidence Limits" in out


def test_hplogistic_oddsratio_adds_confidence_interval_table():
    """The ODDSRATIO statement prints an additional point-estimate + CI table."""
    import io, sys
    buf = io.StringIO()
    sys.stdout = buf
    try:
        _run(HPLOGISTIC_OR_SAS)
    finally:
        sys.stdout = sys.__stdout__
    out = buf.getvalue()
    # Our block prints "95% Wald" and "Point Estimate"
    assert "Point Estimate" in out or "95% Wald" in out

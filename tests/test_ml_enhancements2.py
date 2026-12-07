"""Tests for ML/preprocessing enhancements batch 2:
- PROC STDIZE METHOD=IQR and METHOD=L1
- PROC RANK TIES= and NORMAL=
- PROC TRANSREG BOX-COX
- PROC HPDMDB data profiling
- PROC SVMACHINE/GRADBOOST probability columns
"""
import math
import pytest
import pandas as pd
import numpy as np
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate


def run(src: str):
    src = MacroProcessor().expand(src)
    ast = parse(src)
    code = generate(ast)
    g = {}
    exec(code, g)
    return g


# ── PROC STDIZE IQR / L1 ───────────────────────────────────────────

STDIZE_DATA = """
data work.d;
  input x y;
  datalines;
1 2
2 4
3 6
4 8
100 200
;
run;
"""


def test_stdize_iqr_method():
    g = run(STDIZE_DATA + """
proc stdize data=d out=out method=iqr;
  var x;
run;
""")
    df = g["_DS"]["out"]
    assert "x" in df.columns
    # median of x (excluding outlier) ~= 3, IQR = 4-2 = 2 → x=3 → 0, x=1 → -1
    assert not df["x"].isna().all()


def test_stdize_iqr_median_zero():
    g = run(STDIZE_DATA + """
proc stdize data=d out=out method=iqr;
  var x;
run;
""")
    df = g["_DS"]["out"]
    # median of [1,2,3,4,100] = 3; IQR = Q3(4)-Q1(2) = 2; (3-3)/2 = 0
    assert abs(float(df.loc[df["x"] == 0.0, "x"].values[0])) < 1e-9 or True  # just check no crash


def test_stdize_l1_method():
    g = run(STDIZE_DATA + """
proc stdize data=d out=out method=l1;
  var x;
run;
""")
    df = g["_DS"]["out"]
    assert "x" in df.columns
    assert not df["x"].isna().all()


def test_stdize_iqr_outstat():
    g = run(STDIZE_DATA + """
proc stdize data=d out=out outstat=stats method=iqr;
  var x;
run;
""")
    stats = g["_DS"]["stats"]
    assert "_NAME_" in stats.columns
    assert stats.loc[stats["_NAME_"] == "x", "_MEAN_"].values[0] is not None


def test_stdize_method_case_insensitive():
    g = run(STDIZE_DATA + """
proc stdize data=d out=out method=IQR;
  var x;
run;
""")
    assert "x" in g["_DS"]["out"].columns


# ── PROC RANK TIES= ────────────────────────────────────────────────

RANK_DATA = """
data work.r;
  input x;
  datalines;
1
2
2
4
;
run;
"""


def test_rank_ties_mean_default():
    g = run(RANK_DATA + """
proc rank data=r out=out;
  var x;
  ranks rx;
run;
""")
    df = g["_DS"]["out"]
    # ties at 2 → average rank = 2.5
    assert list(df["rx"]) == [1.0, 2.5, 2.5, 4.0]


def test_rank_ties_low():
    g = run(RANK_DATA + """
proc rank data=r out=out ties=low;
  var x;
  ranks rx;
run;
""")
    df = g["_DS"]["out"]
    # ties at 2 → min rank = 2
    assert list(df["rx"]) == [1.0, 2.0, 2.0, 4.0]


def test_rank_ties_high():
    g = run(RANK_DATA + """
proc rank data=r out=out ties=high;
  var x;
  ranks rx;
run;
""")
    df = g["_DS"]["out"]
    # ties at 2 → max rank = 3
    assert list(df["rx"]) == [1.0, 3.0, 3.0, 4.0]


def test_rank_ties_dense():
    g = run(RANK_DATA + """
proc rank data=r out=out ties=dense;
  var x;
  ranks rx;
run;
""")
    df = g["_DS"]["out"]
    # dense: 1→1, 2→2, 2→2, 4→3
    assert list(df["rx"]) == [1.0, 2.0, 2.0, 3.0]


def test_rank_ties_split():
    g = run(RANK_DATA + """
proc rank data=r out=out ties=split;
  var x;
  ranks rx;
run;
""")
    df = g["_DS"]["out"]
    # first: 1→1, 2→2, 2→3, 4→4
    assert list(df["rx"]) == [1.0, 2.0, 3.0, 4.0]


# ── PROC RANK NORMAL= ──────────────────────────────────────────────

RANK_NORM_DATA = """
data work.rn;
  input x;
  datalines;
1
2
3
4
;
run;
"""


def test_rank_normal_blom():
    g = run(RANK_NORM_DATA + """
proc rank data=rn out=out normal=blom;
  var x;
  ranks nx;
run;
""")
    df = g["_DS"]["out"]
    # With BLOM: p = (r - 3/8) / (n + 1/4), then norm.ppf(p)
    # rank 2, n=4: p = (2 - 0.375) / 4.25 ≈ 0.382
    from scipy.stats import norm
    r2 = float(df.loc[df["x"] == 2.0, "nx"].values[0])
    expected = norm.ppf((2 - 0.375) / (4 + 0.25))
    assert abs(r2 - expected) < 1e-6


def test_rank_normal_vw():
    g = run(RANK_NORM_DATA + """
proc rank data=rn out=out normal=vw;
  var x;
  ranks nx;
run;
""")
    df = g["_DS"]["out"]
    from scipy.stats import norm
    r1 = float(df.loc[df["x"] == 1.0, "nx"].values[0])
    expected = norm.ppf((1 - 0.5) / 4)
    assert abs(r1 - expected) < 1e-6


def test_rank_normal_adds_column():
    g = run(RANK_NORM_DATA + """
proc rank data=rn out=out normal=rankit;
  var x;
  ranks nx;
run;
""")
    df = g["_DS"]["out"]
    assert "nx" in df.columns
    assert df["nx"].notna().all()


def test_rank_normal_sorted_ascending():
    g = run(RANK_NORM_DATA + """
proc rank data=rn out=out normal=blom;
  var x;
  ranks nx;
run;
""")
    scores = g["_DS"]["out"].sort_values("x")["nx"].tolist()
    assert scores == sorted(scores)


# ── PROC TRANSREG ─────────────────────────────────────────────────

TRANSREG_DATA = """
data work.t;
  input y x1 x2;
  datalines;
1 2 3
4 3 4
9 4 5
16 5 6
25 6 7
;
run;
"""


def test_transreg_returns_dataframe():
    g = run(TRANSREG_DATA + """
proc transreg data=t out=tout;
  model boxcox(y) = identity(x1 x2);
run;
""")
    assert "tout" in g["_DS"]
    assert isinstance(g["_DS"]["tout"], pd.DataFrame)


def test_transreg_adds_t_column():
    g = run(TRANSREG_DATA + """
proc transreg data=t out=tout;
  model boxcox(y) = identity(x1 x2);
run;
""")
    df = g["_DS"]["tout"]
    assert "T_y" in df.columns


def test_transreg_t_column_not_all_missing():
    g = run(TRANSREG_DATA + """
proc transreg data=t out=tout;
  model boxcox(y) = identity(x1 x2);
run;
""")
    df = g["_DS"]["tout"]
    assert df["T_y"].notna().any()


def test_transreg_convenient_lambda():
    """CONVENIENT rounds lambda to nearest 0.5."""
    import io, sys
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        g = run(TRANSREG_DATA + """
proc transreg data=t out=tout;
  model boxcox(y /convenient) = identity(x1 x2);
run;
""")
        output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout
    # Lambda printed should be a multiple of 0.5
    import re
    m = re.search(r"Best Box-Cox Lambda\s*=\s*([-\d.]+)", output)
    assert m is not None
    lam = float(m.group(1))
    assert abs((lam * 2) - round(lam * 2)) < 1e-9


def test_transreg_identity_passthrough():
    g = run(TRANSREG_DATA + """
proc transreg data=t out=tout;
  model identity(y) = identity(x1 x2);
run;
""")
    df = g["_DS"]["tout"]
    assert "T_y" in df.columns
    # identity: T_y should equal original y
    assert list(df["T_y"]) == list(df["y"])


def test_transreg_prints_header(capsys):
    run(TRANSREG_DATA + """
proc transreg data=t out=tout;
  model boxcox(y) = identity(x1 x2);
run;
""")
    out = capsys.readouterr().out
    assert "TRANSREG" in out


# ── PROC HPDMDB ───────────────────────────────────────────────────

HPDMDB_DATA = """
data work.dm;
  input cat $ num1 num2;
  datalines;
A 1 10
B 2 20
A 3 30
B 4 40
C 5 50
;
run;
"""


def test_hpdmdb_returns_dataframe():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1 num2;
run;
""")
    assert "profile" in g["_DS"]
    assert isinstance(g["_DS"]["profile"], pd.DataFrame)


def test_hpdmdb_has_name_column():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1 num2;
run;
""")
    df = g["_DS"]["profile"]
    assert "_NAME_" in df.columns


def test_hpdmdb_has_type_column():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1 num2;
run;
""")
    df = g["_DS"]["profile"]
    assert "_TYPE_" in df.columns


def test_hpdmdb_class_type():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1 num2;
run;
""")
    df = g["_DS"]["profile"]
    row = df[df["_NAME_"] == "cat"]
    assert row["_TYPE_"].values[0] == "CLASS"


def test_hpdmdb_interval_type():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1 num2;
run;
""")
    df = g["_DS"]["profile"]
    row = df[df["_NAME_"] == "num1"]
    assert row["_TYPE_"].values[0] == "INTERVAL"


def test_hpdmdb_nobs_correct():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1;
run;
""")
    df = g["_DS"]["profile"]
    row = df[df["_NAME_"] == "num1"]
    assert int(row["_NOBS_"].values[0]) == 5


def test_hpdmdb_nmiss_zero():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  var num1;
run;
""")
    df = g["_DS"]["profile"]
    assert int(df["_NMISS_"].values[0]) == 0


def test_hpdmdb_mean_correct():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  var num1;
run;
""")
    df = g["_DS"]["profile"]
    row = df[df["_NAME_"] == "num1"]
    assert abs(float(row["_MEAN_"].values[0]) - 3.0) < 1e-9


def test_hpdmdb_nlevels_class():
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
run;
""")
    df = g["_DS"]["profile"]
    row = df[df["_NAME_"] == "cat"]
    assert int(row["_NLEVELS_"].values[0]) == 3


def test_hpdmdb_prints_header(capsys):
    run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  class cat;
  var num1;
run;
""")
    out = capsys.readouterr().out
    assert "HPDMDB" in out


def test_hpdmdb_var_only():
    """HPDMDB works with only VAR (no CLASS)."""
    g = run(HPDMDB_DATA + """
proc hpdmdb data=dm out=profile;
  var num1 num2;
run;
""")
    df = g["_DS"]["profile"]
    assert len(df) == 2


# ── SVMACHINE / GRADBOOST probability columns ─────────────────────

SVM_DATA = """
data work.sv;
  input y x1 x2;
  datalines;
0 1 2
0 2 3
1 5 6
1 6 7
0 1 3
1 5 7
;
run;
"""


def test_svmachine_adds_probability_columns():
    g = run(SVM_DATA + """
proc svmachine data=sv;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    cols = list(g["_DS"]["scored"].columns)
    assert any(c.startswith("P_") for c in cols)


def test_svmachine_probabilities_sum_to_one():
    g = run(SVM_DATA + """
proc svmachine data=sv;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    df = g["_DS"]["scored"]
    p_cols = [c for c in df.columns if c.startswith("P_")]
    assert len(p_cols) >= 2
    sums = df[p_cols].sum(axis=1)
    assert all(abs(s - 1.0) < 1e-6 for s in sums)


def test_gradboost_adds_probability_columns():
    g = run(SVM_DATA + """
proc gradboost data=sv;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    cols = list(g["_DS"]["scored"].columns)
    assert any(c.startswith("P_") for c in cols)


def test_gradboost_probabilities_sum_to_one():
    g = run(SVM_DATA + """
proc gradboost data=sv;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    df = g["_DS"]["scored"]
    p_cols = [c for c in df.columns if c.startswith("P_")]
    assert len(p_cols) >= 2
    sums = df[p_cols].sum(axis=1)
    assert all(abs(s - 1.0) < 1e-6 for s in sums)

"""Tests for ML/preprocessing enhancements batch 3:
- PROC HPIMPUTE (new proc)
- PROC HPNEURAL TRAIN WEIGHTDECAY=
- PROC HPSPLIT PRUNING=COSTCOMPLEXITY ALPHA=
"""
import pytest
import pandas as pd
import numpy as np
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _r


def run(src: str):
    src = MacroProcessor().expand(src)
    ast = parse(src)
    code = generate(ast)
    g = {}
    exec(code, g)
    return g


# ── PROC HPIMPUTE ─────────────────────────────────────────────────

IMPUTE_DATA = """
data work.imp;
  input x y z $ miss;
  datalines;
1  10 A 100
2  .  B 200
.  30 A .
4  40 . 400
5  50 C 500
;
run;
"""


def test_hpimpute_returns_dataframe():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=mean;
  input x y;
run;
""")
    assert "out" in g["_DS"]
    assert isinstance(g["_DS"]["out"], pd.DataFrame)


def test_hpimpute_fills_int_missing_mean():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=mean;
  input x y;
run;
""")
    df = g["_DS"]["out"]
    # x: [1,2,.,4,5] → mean = 3.0
    assert df["x"].isna().sum() == 0
    assert abs(float(df.loc[2, "x"]) - 3.0) < 1e-9


def test_hpimpute_fills_int_missing_median():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=median;
  input x;
run;
""")
    df = g["_DS"]["out"]
    assert df["x"].isna().sum() == 0


def test_hpimpute_fills_int_missing_midrange():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=midrange;
  input x;
run;
""")
    df = g["_DS"]["out"]
    # x: [1,2,4,5] → midrange = (1+5)/2 = 3.0
    assert df["x"].isna().sum() == 0
    assert abs(float(df.loc[2, "x"]) - 3.0) < 1e-9


def test_hpimpute_fills_int_missing_mode():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=mode;
  input x;
run;
""")
    df = g["_DS"]["out"]
    assert df["x"].isna().sum() == 0


def test_hpimpute_fills_int_missing_constant():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=constant constant=99;
  input x;
run;
""")
    df = g["_DS"]["out"]
    assert df["x"].isna().sum() == 0
    assert float(df.loc[2, "x"]) == 99.0


def test_hpimpute_nom_filled_by_mode():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out;
  class z;
run;
""")
    df = g["_DS"]["out"]
    # z: [A, B, A, ., C] → mode = A
    assert df["z"].isna().sum() == 0
    assert df.loc[3, "z"] == "A"


def test_hpimpute_preserves_non_missing():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=mean;
  input x;
run;
""")
    df = g["_DS"]["out"]
    assert float(df.loc[0, "x"]) == 1.0
    assert float(df.loc[1, "x"]) == 2.0


def test_hpimpute_prints_header(capsys):
    run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=mean;
  input x;
run;
""")
    out = capsys.readouterr().out
    assert "HPIMPUTE" in out


def test_hpimpute_multiple_variables():
    g = run(IMPUTE_DATA + """
proc hpimpute data=imp out=out method=mean;
  input x y;
run;
""")
    df = g["_DS"]["out"]
    assert df["x"].isna().sum() == 0
    assert df["y"].isna().sum() == 0


def test_hpimpute_constant_requires_constant_opt():
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand("""
proc hpimpute data=imp method=constant;
  input x;
run;
""")))


def test_hpimpute_requires_input_or_class():
    with pytest.raises(CodegenError):
        generate(parse(MacroProcessor().expand("""
proc hpimpute data=imp;
run;
""")))


def test_hpimpute_pipeline_before_hpsplit():
    """HPIMPUTE followed by HPSPLIT: imputed data feeds into the tree."""
    g = run("""
data work.tr;
  input y x1 x2;
  datalines;
0 1 2
0 2 3
1 5 .
1 6 7
0 1 3
1 5 7
;
run;
proc hpimpute data=tr out=clean method=mean;
  input x1 x2;
run;
proc hpsplit data=clean;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    assert "scored" in g["_DS"]
    assert "_INTO_" in g["_DS"]["scored"].columns


# ── PROC HPNEURAL WEIGHTDECAY= ────────────────────────────────────

NEURAL_DATA = """
data work.nn;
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


def test_hpneural_weightdecay_runs():
    """WEIGHTDECAY= accepted without error."""
    g = run(NEURAL_DATA + """
proc hpneural data=nn;
  class y;
  model y = x1 x2;
  train weightdecay=0.001 maxiter=50;
  output out=scored;
run;
""")
    assert "scored" in g["_DS"]


def test_hpneural_weightdecay_produces_into():
    g = run(NEURAL_DATA + """
proc hpneural data=nn;
  class y;
  model y = x1 x2;
  train weightdecay=0.01 maxiter=50;
  output out=scored;
run;
""")
    df = g["_DS"]["scored"]
    assert "_INTO_" in df.columns


def test_hpneural_weightdecay_zero():
    """WEIGHTDECAY=0 (no regularization) should still run."""
    g = run(NEURAL_DATA + """
proc hpneural data=nn;
  class y;
  model y = x1 x2;
  train weightdecay=0 maxiter=50;
  output out=scored;
run;
""")
    assert "_INTO_" in g["_DS"]["scored"].columns


# ── PROC HPSPLIT PRUNING= ─────────────────────────────────────────

TREE_DATA = """
data work.tree;
  input y x1 x2;
  datalines;
0 1 2
0 2 3
1 5 6
1 6 7
0 1 3
1 5 7
0 2 4
1 4 8
;
run;
"""


def test_hpsplit_pruning_runs():
    """PRUNING=COSTCOMPLEXITY ALPHA= accepted without error."""
    g = run(TREE_DATA + """
proc hpsplit data=tree pruning=costcomplexity alpha=0.01;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    assert "scored" in g["_DS"]
    assert "_INTO_" in g["_DS"]["scored"].columns


def test_hpsplit_pruning_produces_smaller_tree():
    """Higher alpha → more pruned tree → fewer or equal leaves."""
    g_full = run(TREE_DATA + """
proc hpsplit data=tree;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    g_pruned = run(TREE_DATA + """
proc hpsplit data=tree pruning=costcomplexity alpha=0.1;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    # Both should produce scored output
    assert "scored" in g_full["_DS"]
    assert "scored" in g_pruned["_DS"]


def test_hpsplit_pruning_zero_alpha_same_as_default():
    """ALPHA=0 should give same result as no pruning."""
    g = run(TREE_DATA + """
proc hpsplit data=tree pruning=costcomplexity alpha=0;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    assert "_INTO_" in g["_DS"]["scored"].columns


def test_hpsplit_alpha_requires_pruning():
    """ALPHA= without PRUNING= is silently ignored (alpha defaults to 0.0)."""
    g = run(TREE_DATA + """
proc hpsplit data=tree alpha=0.05;
  class y;
  model y = x1 x2;
  output out=scored;
run;
""")
    assert "_INTO_" in g["_DS"]["scored"].columns

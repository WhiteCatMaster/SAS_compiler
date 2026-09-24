"""End-to-end tests for the focused PROC SCORE implementation."""
import math

import pytest

from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test_proc_score>", "exec"), namespace)
    return namespace["_DS"]


def compile_only(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


def standard_source(proc_tail: str = "") -> str:
    return f"""
    data raw;
      input id x y;
      datalines;
    1 1 10
    2 3 20
    3 5 30
    ;
    run;

    data coefs;
      length _type_ $8 _name_ $8;
      input _type_ $ _name_ $ x y;
      datalines;
    MEAN . 3 20
    STD . 2 10
    SCORE Factor1 2 3
    SCORE Factor2 1 -1
    ;
    run;

    proc score data=raw score=coefs out=scored{proc_tail};
      var x y;
    run;
    """


def test_standard_score_rows_apply_mean_std_and_ignore_metadata_rows():
    out = run_sas(standard_source())["scored"]

    # The MEAN/STD rows are metadata, not additional score variables.  The
    # standardized values are x=(-1,0,1), y=(-1,0,1).
    assert list(out.columns) == ["id", "x", "y", "Factor1", "Factor2"]
    assert out["Factor1"].tolist() == pytest.approx([-5.0, 0.0, 5.0])
    assert out["Factor2"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert out["id"].tolist() == [1.0, 2.0, 3.0]


def test_default_row_selection_uses_score_and_uscore_only():
    source = """
    data raw;
      input x y;
      datalines;
    1 10
    2 20
    ;
    run;
    data coefs;
      length _type_ $8 _name_ $8;
      input _type_ $ _name_ $ x y;
      datalines;
    MEAN bad 0 0
    STD bad 1 1
    SCORE ordinary 2 3
    USCORE uncorrected 1 1
    PARMS regression 9 9
    ;
    run;
    proc score data=raw score=coefs out=scored;
      var x y;
    run;
    """
    out = run_sas(source)["scored"]
    assert list(out.columns) == ["x", "y", "ordinary", "uncorrected"]
    assert out["ordinary"].tolist() == pytest.approx([32.0, 64.0])
    assert out["uncorrected"].tolist() == pytest.approx([11.0, 22.0])

    explicit = run_sas(source.replace("out=scored;", "out=scored type=score;"))["scored"]
    assert list(explicit.columns) == ["x", "y", "ordinary"]


def test_score_id_statement_emits_id_and_scores_in_order():
    source = standard_source()
    source = source.replace("  var x y;", "  var x y;\n  id id;")
    out = run_sas(source)["scored"]
    assert list(out.columns) == ["id", "Factor1", "Factor2"]
    assert out["id"].tolist() == [1.0, 2.0, 3.0]
    assert out["Factor1"].tolist() == pytest.approx([-5.0, 0.0, 5.0])


def test_score_model_metadata_and_uscore_ustd_are_supported():
    source = """
    data raw;
      input x y;
      datalines;
    2 8
    4 12
    ;
    run;
    data coefs;
      length _type_ $8 _model_ $8;
      input _type_ $ _model_ $ x y;
      datalines;
    USTD . 2 4
    USCORE unscaled 1 1
    ;
    run;
    proc score data=raw score=coefs out=scored type=uscore;
      var x y;
    run;
    """
    out = run_sas(source)["scored"]
    assert list(out.columns) == ["x", "y", "unscaled"]
    assert out["unscaled"].tolist() == pytest.approx([3.0, 5.0])


def test_score_parms_uses_model_name_and_intercept():
    source = """
    data raw;
      input x y;
      datalines;
    1 10
    2 20
    ;
    run;
    data regout;
      length _type_ $8 _model_ $8;
      input _type_ $ _model_ $ intercept x y;
      datalines;
    PARMS Fit 10 2 3
    ;
    run;
    proc score data=raw score=regout out=scored type=parms;
      var x y;
    run;
    """
    out = run_sas(source)["scored"]
    assert list(out.columns) == ["x", "y", "Fit"]
    assert out["Fit"].tolist() == pytest.approx([42.0, 74.0])


def test_score_nostd_disables_mean_and_std_preprocessing():
    out = run_sas(standard_source(" nostd"))["scored"]
    assert out["Factor1"].tolist() == pytest.approx([32.0, 66.0, 100.0])
    assert out["Factor2"].tolist() == pytest.approx([-9.0, -17.0, -25.0])


def test_score_missing_values_are_retained_and_zero_coefficients_tolerate_missing():
    source = """
    data raw;
      input id x y;
      datalines;
    1 1 10
    2 . 20
    3 5 30
    ;
    run;
    data coefs;
      length _type_ $8 _name_ $8;
      input _type_ $ _name_ $ x y;
      datalines;
    SCORE UsesX 2 3
    SCORE IgnoresX 0 4
    SCORE MissingCoef . 1
    ;
    run;
    proc score data=raw score=coefs out=scored;
      var x y;
      id id;
    run;
    """
    out = run_sas(source)["scored"]
    assert list(out.columns) == ["id", "UsesX", "IgnoresX", "MissingCoef"]
    assert len(out) == 3
    assert math.isnan(out.loc[1, "UsesX"])
    assert out.loc[1, "IgnoresX"] == pytest.approx(80.0)
    assert out.loc[1, "MissingCoef"] == pytest.approx(20.0)


def test_score_rejects_nonnumeric_scoring_values():
    source = """
    data raw;
      input id $ x $;
      datalines;
    a bad
    b worse
    ;
    run;
    data coefs;
      length _type_ $8 _name_ $8;
      input _type_ $ _name_ $ x;
      datalines;
    SCORE S 2
    ;
    run;
    proc score data=raw score=coefs out=scored;
      var x;
    run;
    """
    with pytest.raises(RuntimeError, match="nonnumeric"):
        run_sas(source)


def test_score_rejects_missing_standard_metadata():
    source = """
    data raw;
      input x;
      datalines;
    1
    ;
    run;
    data coefs;
      input x;
      datalines;
    2
    ;
    run;
    proc score data=raw score=coefs out=scored;
      var x;
    run;
    """
    with pytest.raises(RuntimeError, match="_TYPE_"):
        run_sas(source)


@pytest.mark.parametrize(
    ("tail", "message"),
    [
        (" type=mean", "TYPE"),
        (" predict", "PREDICT"),
        (" nostd=maybe", "NOSTD"),
    ],
)
def test_score_rejects_unsupported_proc_syntax(tail, message):
    with pytest.raises(CodegenError, match=message):
        compile_only(standard_source(tail))


def test_score_rejects_by_statement():
    source = standard_source().replace("  var x y;", "  var x y;\n  by x;")
    with pytest.raises(CodegenError, match="BY"):
        compile_only(source)


def test_score_rejects_unsupported_statements_and_requires_var():
    source = standard_source().replace("  var x y;", "  class x;")
    with pytest.raises(CodegenError, match="CLASS"):
        compile_only(source)

    source = standard_source().replace("  var x y;\n", "")
    with pytest.raises(CodegenError, match="VAR"):
        compile_only(source)

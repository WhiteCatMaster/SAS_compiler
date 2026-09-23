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


def test_plan_row_count_and_treatment_balance():
    src = """
    proc plan seed=123;
      factors units=6 trt=2;
      output out=design;
    run;
    """
    ds = run_sas(src)
    out = ds["design"]
    assert len(out) == 6
    assert set(out.columns) == {"units", "trt"}
    # each treatment level appears exactly n/k = 3 times
    counts = out["trt"].value_counts().to_dict()
    assert counts == {1: 3, 2: 3}
    # units column is a permutation of 1..6
    assert sorted(out["units"].tolist()) == [1, 2, 3, 4, 5, 6]


def test_plan_seed_reproducibility():
    src = """
    proc plan seed=42;
      factors units=6 trt=2;
      output out=design;
    run;
    """
    ds1 = run_sas(src)
    ds2 = run_sas(src)
    assert list(ds1["design"]["units"]) == list(ds2["design"]["units"])
    assert list(ds1["design"]["trt"]) == list(ds2["design"]["trt"])


def test_plan_different_seeds_differ():
    def make(seed):
        return f"""
        proc plan seed={seed};
          factors units=20 trt=4;
          output out=design;
        run;
        """
    ds1 = run_sas(make(1))
    ds2 = run_sas(make(2))
    out1 = ds1["design"]
    out2 = ds2["design"]
    # extremely unlikely that both the unit order and the treatment
    # assignment are identical across two different seeds for n=20
    same_units = list(out1["units"]) == list(out2["units"])
    same_trt = list(out1["trt"]) == list(out2["trt"])
    assert not (same_units and same_trt)


def test_plan_output_shape_and_columns():
    src = """
    proc plan seed=7;
      factors plot=12 dose=3;
      output out=design;
    run;
    """
    ds = run_sas(src)
    out = ds["design"]
    assert list(out.columns) == ["plot", "dose"]
    assert len(out) == 12
    assert set(out["dose"].unique()) == {1, 2, 3}
    assert sorted(out["plot"].tolist()) == list(range(1, 13))


def test_plan_uneven_division_raises():
    src = """
    proc plan seed=1;
      factors units=10 trt=3;
      output out=design;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_plan_wrong_factor_count_raises():
    src = """
    proc plan seed=1;
      factors units=10;
      output out=design;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)


def test_plan_missing_output_raises():
    src = """
    proc plan seed=1;
      factors units=10 trt=5;
    run;
    """
    with pytest.raises(CodegenError):
        run_sas(src)

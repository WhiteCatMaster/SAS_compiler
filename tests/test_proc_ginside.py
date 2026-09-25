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


def check_sas(source: str):
    """Parse + validate code generation without executing."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    return generate(prog)


_DATA = """
data points;
  input xvar yvar;
  datalines;
0.5 0.5
2.0 2.0
0.2 0.2
;
run;
data polygons;
  input poly_id x y;
  datalines;
1 0 0
1 1 0
1 1 1
1 0 1
;
run;
"""


def test_ginside_classifies_points_and_prints_counts(capsys):
    ds = run_sas(
        _DATA
        + "proc ginside data=points map=polygons out=inout; "
          "id poly_id; x xvar; y yvar; run;\n"
    )
    out = ds["inout"]
    assert list(out["inside"]) == [1, 0, 1]
    assert out["poly_id"].iloc[0] == 1
    assert out["poly_id"].iloc[1] != out["poly_id"].iloc[0]
    report = capsys.readouterr().out
    assert "The GINSIDE Procedure" in report
    assert "Inclusion counts:" in report
    assert "2 inside" in report


def test_ginside_can_infer_per_id_polygon_dataset():
    source = """
    data points;
      input poly_id $ xvar yvar;
      datalines;
      a 0.5 0.5
      b 3.5 3.5
      ;
    run;
    data polygona;
      input xvar yvar;
      datalines;
      0 0
      1 0
      1 1
      0 1
      ;
    run;
    data polygonb;
      input xvar yvar;
      datalines;
      3 3
      4 3
      4 4
      3 4
      ;
    run;
    proc ginside data=points out=inout; id poly_id; x xvar; y yvar; run;
    """
    out = run_sas(source)["inout"]
    assert list(out["inside"]) == [1, 1]


def test_ginside_requires_coordinate_statements():
    with pytest.raises(CodegenError, match="X|Y"):
        check_sas(_DATA + "proc ginside data=points map=polygons; id poly_id; run;\n")


def test_ginside_rejects_unknown_option():
    with pytest.raises(CodegenError, match="unsupported"):
        check_sas(
            _DATA
            + "proc ginside data=points map=polygons mystery=1; "
              "id poly_id; x xvar; y yvar; run;\n"
        )

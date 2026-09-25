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
data candidates;
  input x1 x2;
  datalines;
-1 -1
-1 1
1 -1
1 1
0 0
2 0
0 2
-2 0
;
run;
"""


def test_optex_selects_seeded_exact_subset_and_reports_efficiency(capsys):
    ds = run_sas(
        _DATA
        + "proc optex data=candidates seed=7; model x1 x2; "
          "generate n=4 out=design; run;\n"
    )
    out = ds["design"]
    assert list(out.columns) == ["x1", "x2"]
    assert len(out) == 4
    report = capsys.readouterr().out
    assert "The OPTEX Procedure" in report
    assert "D-efficiency" in report
    assert "relative to random start" in report


def test_optex_seed_is_reproducible():
    source = (
        _DATA
        + "proc optex data=candidates seed=19; model x1 x2; "
          "generate n=4 out=design; run;\n"
    )
    first = run_sas(source)["design"]
    second = run_sas(source)["design"]
    assert first.equals(second)


def test_optex_rejects_interactions():
    with pytest.raises(CodegenError, match="interaction|main-effect"):
        check_sas(
            _DATA
            + "proc optex data=candidates; model x1*x2; "
              "generate n=4 out=design; run;\n"
        )


def test_optex_requires_generate_n_and_out():
    with pytest.raises(CodegenError, match="GENERATE"):
        check_sas(_DATA + "proc optex data=candidates; model x1 x2; run;\n")

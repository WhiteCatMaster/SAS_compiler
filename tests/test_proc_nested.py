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


def test_nested_one_way(capsys):
    src = (
        "data a; input g $ y; datalines;\nx 0\nx 2\ny 10\ny 12\n;\nrun;\n"
        "proc nested data=a; class g; var y; run;\n"
    )
    run_sas(src)
    out = capsys.readouterr().out
    assert "NESTED" in out
    assert "Residual" in out


def test_nested_two_level_balanced():
    import sas_compiler.runtime as _rt
    import pandas as pd
    rows = []
    for a in range(3):
        for b in range(2):
            for k in range(4):
                rows.append((f"A{a}", f"B{a}{b}", 10 * a + b + 0.1 * k))
    df = pd.DataFrame(rows, columns=["a", "b", "y"])
    comps = _rt.proc_nested_fit(df, ["a", "b"], ["y"])["y"]
    got = {label: value for label, value, _ in comps}
    assert got["a"] == pytest.approx(99.75, rel=1e-6)
    assert got["b"] == pytest.approx(0.4958, rel=1e-3)
    assert got["Residual"] == pytest.approx(1 / 60, rel=1e-6)


def test_nested_three_level_balanced():
    import sas_compiler.runtime as _rt
    import pandas as pd
    rows = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for k in range(3):
                    rows.append((f"A{a}", f"B{b}", f"C{c}", 100 * a + 10 * b + c))
    df = pd.DataFrame(rows, columns=["a", "b", "c", "y"])
    comps = _rt.proc_nested_fit(df, ["a", "b", "c"], ["y"])["y"]
    got = {label: value for label, value, _ in comps}
    # Balanced EMS recovers the level spreads (residual is 0: constant cells).
    assert got["a"] == pytest.approx(4975.0, rel=1e-6)
    assert got["b"] == pytest.approx(49.75, rel=1e-6)
    assert got["c"] == pytest.approx(0.5, rel=1e-6)


def test_nested_unbalanced_three_level_rejected():
    import sas_compiler.runtime as _rt
    import pandas as pd
    df = pd.DataFrame({
        "a": ["x", "x", "x", "x", "y", "y"],
        "b": ["p", "p", "q", "q", "p", "p"],
        "c": ["u", "u", "u", "u", "u", "u"],
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    with pytest.raises(ValueError, match="balanced"):
        _rt.proc_nested_fit(df, ["a", "b", "c"], ["y"])


def test_nested_requires_class_and_var():
    with pytest.raises(CodegenError):
        check_sas("data a; x=1; run;\nproc nested data=a; var x; run;\n")
    with pytest.raises(CodegenError):
        check_sas("data a; x=1; run;\nproc nested data=a; class x; run;\n")

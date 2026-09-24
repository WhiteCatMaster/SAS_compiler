import numpy as np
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


def _trend_source(n=60, seed=5) -> str:
    rng = np.random.default_rng(seed)
    lines = "\n".join(f"{0.3 * i + float(rng.normal()):.4f}" for i in range(n))
    return f"data u; input y; datalines;\n{lines}\n;\nrun;\n"


def test_ucm_forecast_trend():
    ds = run_sas(
        _trend_source()
        + "proc ucm data=u; model y; level; slope; forecast lead=4 outfor=uf; run;\n"
    )
    assert list(ds["uf"].columns) == ["lead", "forecast", "se", "lower", "upper"]
    assert list(ds["uf"]["lead"]) == [1, 2, 3, 4]
    assert (ds["uf"]["forecast"].diff().dropna() > 0).all()
    assert ((ds["uf"]["lower"] <= ds["uf"]["forecast"])
            & (ds["uf"]["forecast"] <= ds["uf"]["upper"])).all()


def test_ucm_default_irregular(capsys):
    run_sas(_trend_source() + "proc ucm data=u; model y; estimate; run;\n")
    assert "UCM" in capsys.readouterr().out


def test_ucm_seasonal():
    rng = np.random.default_rng(9)
    vals = [10 + 2 * (i % 4) + float(rng.normal(scale=0.2)) for i in range(48)]
    lines = "\n".join(f"{v:.4f}" for v in vals)
    ds = run_sas(
        f"data s; input y; datalines;\n{lines}\n;\nrun;\n"
        "proc ucm data=s; model y; season(length=4); forecast lead=2 outfor=sf; run;\n"
    )
    assert len(ds["sf"]) == 2


def test_ucm_requires_model():
    with pytest.raises(CodegenError):
        check_sas(_trend_source() + "proc ucm data=u; level; run;\n")


def test_ucm_cycle_rejected():
    with pytest.raises(CodegenError):
        check_sas(_trend_source() + "proc ucm data=u; model y; cycle; run;\n")

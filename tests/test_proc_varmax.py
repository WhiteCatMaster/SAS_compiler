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


def _var_source() -> str:
    rng = np.random.default_rng(3)
    eps = rng.normal(size=(150, 2))
    mat = np.array([[0.5, 0.1], [0.0, 0.4]])
    vals = np.zeros((150, 2))
    for t in range(1, 150):
        vals[t] = mat @ vals[t - 1] + eps[t]
    lines = "\n".join(f"{a:.4f} {b:.4f}" for a, b in vals)
    return f"data v; input s1 s2; datalines;\n{lines}\n;\nrun;\n"


def test_varmax_recovers_ar():
    import sas_compiler.runtime as _rt
    import pandas as pd
    rng = np.random.default_rng(3)
    eps = rng.normal(size=(400, 2))
    mat = np.array([[0.6, 0.0], [0.0, 0.5]])
    vals = np.zeros((400, 2))
    for t in range(1, 400):
        vals[t] = mat @ vals[t - 1] + eps[t]
    df = pd.DataFrame(vals, columns=["s1", "s2"])
    out = _rt.proc_varmax_fit(df, ["s1", "s2"], p=1, q=0,
                              outputs=[("p", None, []), ("r", None, [])])
    assert {"P_s1", "P_s2", "R_s1", "R_s2"} <= set(out.columns)
    # One-step-ahead fitted values track the persistent series (their
    # correlation with the level is roughly the AR coefficient); residuals
    # have roughly the innovation variance with no leftover autocorrelation.
    assert abs(out["P_s1"].corr(df["s1"])) > 0.4
    assert abs(out["R_s1"].std() - 1.0) < 0.2
    assert abs(out["R_s1"].autocorr(lag=1)) < 0.2


def test_varmax_output_statement():
    ds = run_sas(_var_source() + "proc varmax data=v; model s1 s2 / p=1; output out=vo p= r=; run;\n")
    assert {"P_s1", "P_s2", "R_s1", "R_s2"} <= set(ds["vo"].columns)
    assert len(ds["vo"]) == 150


def test_varmax_requires_model():
    with pytest.raises(CodegenError):
        check_sas(_var_source() + "proc varmax data=v; run;\n")


def test_varmax_bad_order_option_rejected():
    with pytest.raises(CodegenError):
        check_sas(_var_source() + "proc varmax data=v; model s1 s2 / p=1 trend=2; run;\n")

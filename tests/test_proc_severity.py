import numpy as np
import pandas as pd
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
from sas_compiler import runtime as _rt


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


def _loss_src(values) -> str:
    lines = "\n".join(f"{v:.4f}" for v in values)
    return f"data l; input w; datalines;\n{lines}\n;\nrun;\n"


def test_severity_picks_lognormal():
    rng = np.random.default_rng(7)
    ds = run_sas(
        _loss_src(rng.lognormal(0, 0.5, 300))
        + "proc severity data=l outest=se; loss w; dist exp logn gamma weibull; run;\n"
    )
    assert set(ds["se"]["dist"]) == {"EXPONENTIAL", "LOGNORMAL", "GAMMA", "WEIBULL"}
    best = ds["se"].loc[ds["se"]["aic"].idxmin(), "dist"]
    assert best == "LOGNORMAL"


def test_severity_alias_and_canonical_names():
    ds = run_sas(
        _loss_src([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        + "proc severity data=l; loss w; dist logn; run;\n"
    )
    assert "l" in ds  # print-only without OUTEST=


def test_severity_nonpositive_rejected():
    with pytest.raises(ValueError, match="strictly positive"):
        _rt.proc_severity_fit(pd.DataFrame({"w": [0.0, 1.0, 2.0]}), "w", ["lognormal"])


def test_severity_unknown_dist_rejected():
    with pytest.raises(CodegenError):
        check_sas(
            _loss_src([1.0, 2.0, 3.0])
            + "proc severity data=l; loss w; dist cauchy; run;\n"
        )


def test_severity_requires_loss_and_dist():
    with pytest.raises(CodegenError):
        check_sas(_loss_src([1.0, 2.0, 3.0]) + "proc severity data=l; dist logn; run;\n")
    with pytest.raises(CodegenError):
        check_sas(_loss_src([1.0, 2.0, 3.0]) + "proc severity data=l; loss w; run;\n")

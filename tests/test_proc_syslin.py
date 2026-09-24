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


def _sim_source(n=400, seed=11) -> str:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = rng.normal(size=n)
    y1 = 2 * z + x1 + rng.normal(size=n)
    y2 = 1 + 0.5 * y1 + x2 + rng.normal(size=n)
    lines = "\n".join(
        f"{a:.4f} {b:.4f} {c:.4f} {d:.4f} {e:.4f}"
        for a, b, c, d, e in zip(y1, y2, x1, x2, z)
    )
    return f"data s; input y1 y2 x1 x2 z; datalines;\n{lines}\n;\nrun;\n"


def test_syslin_2sls_recovers_params():
    import sas_compiler.runtime as _rt
    import pandas as pd
    rng = np.random.default_rng(11)
    n = 2000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = rng.normal(size=n)
    y1 = 2 * z + x1 + rng.normal(size=n)
    y2 = 1 + 0.5 * y1 + x2 + rng.normal(size=n)
    df = pd.DataFrame({"y1": y1, "y2": y2, "x1": x1, "x2": x2, "z": z})
    out = _rt.proc_syslin_2sls(
        df, [("y1", ["z", "x1"]), ("y2", ["y1", "x2"])],
        ["y1", "y2"], ["z"], outputs=[],
    )
    assert abs(out["P_y2"].corr(df["y2"])) > 0.8


def test_syslin_output_statement():
    ds = run_sas(
        _sim_source()
        + "proc syslin data=s; endogenous y1 y2; instruments z; "
          "model y1 = z x1; model y2 = y1 x2; output out=so p= r=; run;\n"
    )
    assert {"P_y1", "P_y2", "R_y1", "R_y2"} <= set(ds["so"].columns)
    assert len(ds["so"]) == 400


def test_syslin_underidentified_rejected():
    import sas_compiler.runtime as _rt
    import pandas as pd
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        "e": [1.0, 0.0, 1.0, 0.0, 1.0],
        "x": [2.0, 1.0, 4.0, 3.0, 5.0],
    })
    with pytest.raises(ValueError, match="underidentified"):
        _rt.proc_syslin_2sls(df, [("y", ["e", "x"])], ["e"], [], outputs=[])


def test_syslin_requires_endogenous():
    with pytest.raises(CodegenError):
        check_sas(_sim_source() + "proc syslin data=s; model y1 = z x1; run;\n")


def test_syslin_method_rejected():
    with pytest.raises(CodegenError):
        check_sas(
            _sim_source()
            + "proc syslin data=s method=ols; endogenous y1; instruments z; "
              "model y1 = z x1; run;\n"
        )

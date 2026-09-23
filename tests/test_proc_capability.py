import pytest

from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the _DS dict of datasets."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def compile_sas(source: str) -> str:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    return generate(prog)


def _datalines(values):
    return "\n".join(str(v) for v in values) + "\n"


# ---------------- capable process (tight within spec) ----------------
def test_capability_capable_process_cp_cpk_above_one(capsys):
    # Tightly simulated around the midpoint of a wide spec window: both
    # Cp and Cpk should come out clearly above 1.0.
    data = [9.98, 9.99, 10.0, 10.01, 10.02, 9.995, 10.005, 10.0, 9.985, 10.015]
    src = f"""
    data x;
      input y;
      datalines;
    {_datalines(data)};
    run;
    proc capability data=x;
      var y;
      spec lsl=9.5 usl=10.5;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The CAPABILITY Procedure" in out
    assert "Basic Statistics" in out
    assert "Specification Limits" in out
    assert "Capability Indices" in out

    import re as _re
    cp = float(_re.search(r"Cp\s+([\d.]+)", out).group(1))
    cpk = float(_re.search(r"Cpk\s+([\d.]+)", out).group(1))
    pp = float(_re.search(r"Pp\s+([\d.]+)", out).group(1))
    ppk = float(_re.search(r"Ppk\s+([\d.]+)", out).group(1))
    assert cp > 1.0
    assert cpk > 1.0
    # Documented scope cut: Pp/Ppk numerically identical to Cp/Cpk here.
    assert pp == pytest.approx(cp)
    assert ppk == pytest.approx(cpk)


# ---------------- off-center process (shifted mean) ----------------
def test_capability_shifted_mean_cpk_below_cp(capsys):
    # Mean sits near the USL, so Cpk should be noticeably lower than Cp
    # (the process is capable of the *spread* but not centered in it).
    data = [10.40, 10.45, 10.50, 10.42, 10.48, 10.44, 10.46]
    src = f"""
    data x;
      input y;
      datalines;
    {_datalines(data)};
    run;
    proc capability data=x;
      var y;
      spec lsl=9.5 usl=10.5;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    import re as _re
    cp = float(_re.search(r"Cp\s+([\d.]+)", out).group(1))
    cpk = float(_re.search(r"Cpk\s+([\d.]+)", out).group(1))
    assert cpk < cp
    assert cpk < 1.0


# ---------------- one-sided spec (USL only) ----------------
def test_capability_one_sided_usl_only(capsys):
    data = [9.9, 10.0, 10.1, 9.95, 10.05, 10.02, 9.98]
    src = f"""
    data x;
      input y;
      datalines;
    {_datalines(data)};
    run;
    proc capability data=x;
      var y;
      spec usl=10.5;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "not applicable" in out  # LSL not applicable
    assert "Cp     .  (not applicable" in out
    import re as _re
    cpk = float(_re.search(r"Cpk\s+([\d.]+)", out).group(1))
    assert cpk > 0


def test_capability_one_sided_lsl_only(capsys):
    data = [9.9, 10.0, 10.1, 9.95, 10.05, 10.02, 9.98]
    src = f"""
    data x;
      input y;
      datalines;
    {_datalines(data)};
    run;
    proc capability data=x;
      var y;
      spec lsl=9.5;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "Cp     .  (not applicable" in out
    import re as _re
    cpk = float(_re.search(r"Cpk\s+([\d.]+)", out).group(1))
    assert cpk > 0


# ---------------- OUTPUT OUT= ----------------
def test_capability_output_out_shape(capsys):
    data = [9.9, 10.0, 10.1, 9.95, 10.05, 10.02, 9.98]
    src = f"""
    data x;
      input y;
      datalines;
    {_datalines(data)};
    run;
    proc capability data=x;
      var y;
      spec lsl=9.5 usl=10.5;
      output out=capstats;
    run;
    """
    ds = run_sas(src)
    assert "capstats" in ds
    out_df = ds["capstats"]
    assert len(out_df) == 1
    for col in ("n", "mean", "std", "lsl", "usl", "cp", "cpk", "pp", "ppk", "pct_out_of_spec"):
        assert col in out_df.columns
    assert out_df.iloc[0]["n"] == 7
    assert out_df.iloc[0]["lsl"] == 9.5
    assert out_df.iloc[0]["usl"] == 10.5


# ---------------- error paths ----------------
def test_capability_requires_var_statement():
    src = """
    data x;
      input y;
      datalines;
    1
    2
    ;
    run;
    proc capability data=x;
      spec lsl=1 usl=2;
    run;
    """
    with pytest.raises(CodegenError, match="VAR statement"):
        compile_sas(src)


def test_capability_spec_requires_lsl_or_usl():
    src = """
    data x;
      input y;
      datalines;
    1
    2
    ;
    run;
    proc capability data=x;
      var y;
      spec;
    run;
    """
    with pytest.raises(CodegenError, match="LSL="):
        compile_sas(src)

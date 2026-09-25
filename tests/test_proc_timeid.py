import pandas as pd
import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
import sas_compiler.runtime as runtime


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
data dates;
  input date;
  datalines;
18262
18263
18265
;
run;
"""


def test_timeid_reports_explicit_interval_alignment_and_gaps(capsys):
    ds = run_sas(
        _DATA
        + "proc timeid data=dates; id date interval=day; run;\n"
    )
    assert list(ds["dates"]["date"]) == [18262, 18263, 18265]
    report = capsys.readouterr().out
    assert "The TIMEID Procedure" in report
    assert "INTERVAL: DAY" in report
    assert "Alignment:" in report
    assert "Gaps report:" in report
    assert "missing periods=1" in report


def test_timeid_detects_weekly_interval_when_interval_is_omitted():
    result = runtime.proc_timeid(
        pd.DataFrame({"date": [18262, 18269, 18276]}), "date"
    )
    assert result["interval"] == "WEEK"
    assert result["missing_periods"] == 0


def test_timeid_accepts_python_datetime_values():
    result = runtime.proc_timeid(
        pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04"])}),
        "date",
    )
    assert result["interval"] == "DAY"
    assert result["missing_periods"] == 1


def test_timeid_rejects_unsupported_interval():
    with pytest.raises(CodegenError, match="INTERVAL"):
        check_sas(_DATA + "proc timeid data=dates; id date interval=hour; run;\n")


def test_timeid_rejects_unsorted_values():
    with pytest.raises(ValueError, match="sorted"):
        runtime.proc_timeid(pd.DataFrame({"date": [3, 1, 2]}), "date", "DAY")

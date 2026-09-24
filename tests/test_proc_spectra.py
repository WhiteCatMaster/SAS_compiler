"""Focused tests for the deterministic PROC SPECTRA v1 subset."""
import math

import numpy as np
import pandas as pd
import pytest

from sas_compiler import runtime as _r
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<spectra-test>", "exec"), namespace)
    return namespace["_DS"]


def data_source(rows: str, variables: str = "y1 y2") -> str:
    return f"""
data src;
  input {variables};
  datalines;
{rows}
;
run;
"""


PERIODIC = data_source(
    "\n".join(
        f"{1 if i % 4 == 1 else -1 if i % 4 == 3 else 0} "
        f"{1 if i % 4 == 0 else -1 if i % 4 == 2 else 0}"
        for i in range(8)
    )
)


def test_periodogram_schema_endpoints_and_coefficient_signs():
    ds = run_sas(
        PERIODIC
        + """
proc spectra data=src out=spec p coef;
  var y1 y2;
run;
"""
    )
    out = ds["spec"]
    assert list(out.columns) == [
        "FREQ", "PERIOD", "COS_01", "SIN_01", "COS_02", "SIN_02", "P_01", "P_02"
    ]
    assert len(out) == 8 // 2 + 1
    assert out["FREQ"].to_numpy() == pytest.approx(
        np.array([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    )
    assert math.isnan(out["PERIOD"].iloc[0])
    assert out["PERIOD"].iloc[1:].to_numpy() == pytest.approx([8, 4, 8 / 3, 2])
    # y1 is sin(pi*t/2), so its sine coefficient is positive; y2 is the
    # corresponding cosine wave.
    assert out["SIN_01"].iloc[2] == pytest.approx(1.0)
    assert out["COS_01"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert out["COS_02"].iloc[2] == pytest.approx(1.0)
    assert out["SIN_02"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert out["P_01"].iloc[2] == pytest.approx(4.0)
    assert out["P_02"].iloc[2] == pytest.approx(4.0)


def test_dc_value_and_adjmean_center_aliases_for_constant_series():
    constant = data_source("\n".join("3 1" for _ in range(8)))
    plain = run_sas(
        constant
        + """
proc spectra data=src out=plain p;
  var y1 y2;
run;
proc spectra data=src out=adjusted p adjmean;
  var y1 y2;
run;
proc spectra data=src out=centered p center;
  var y1 y2;
run;
"""
    )
    assert plain["plain"]["P_01"].iloc[0] == pytest.approx(2 * 8 * 3.0**2)
    assert plain["plain"]["P_02"].iloc[0] == pytest.approx(2 * 8 * 1.0**2)
    for name in ("adjusted", "centered"):
        assert plain[name]["P_01"].iloc[0] == 0.0
        assert plain[name]["P_02"].iloc[0] == 0.0
        assert plain[name]["P_01"].iloc[1:].abs().max() == pytest.approx(0.0, abs=1e-12)
        assert plain[name]["P_02"].iloc[1:].abs().max() == pytest.approx(0.0, abs=1e-12)


def test_out_is_full_grid_and_input_is_not_mutated():
    source = data_source("1 10\n2 20\n3 30\n4 40\n5 50\n6 60")
    ds = run_sas(
        source
        + """
proc spectra data=src out=spec p coef;
  var y1 y2;
run;
"""
    )
    assert len(ds["spec"]) == 4
    assert ds["src"]["y1"].tolist() == [1, 2, 3, 4, 5, 6]
    assert ds["src"]["y2"].tolist() == [10, 20, 30, 40, 50, 60]
    assert "FREQ" not in ds["src"].columns


def test_by_uses_first_appearance_order_and_concatenates_group_grids():
    source = """
data src;
  input g $ y1 y2;
  datalines;
b 1 10
a 2 20
b 3 30
a 4 40
a 6 60
;
run;
proc spectra data=src out=spec p;
  by g;
  var y1 y2;
run;
"""
    out = run_sas(source)["spec"]
    assert out["g"].tolist() == ["b", "b", "a", "a"]
    assert out["FREQ"].iloc[0] == 0.0
    assert out["FREQ"].iloc[1] == pytest.approx(np.pi)  # b has n=2
    assert out["FREQ"].iloc[2] == 0.0  # a's grid starts again
    assert out["FREQ"].iloc[-1] == pytest.approx(2 * np.pi / 3)
    assert len(out) == 2 + 2


def test_data_where_and_observation_windows_apply_before_transform():
    source = data_source("1 1 10\n2 2 20\n3 3 30\n4 4 40\n5 5 50\n6 6 60", "t y1 y2")
    out = run_sas(
        source
        + """
proc spectra data=src(where=(t >= 2) firstobs=2 obs=4) out=spec p;
  var y1 y2;
run;
"""
    )["spec"]
    # Filtered rows are t=2..5; FIRSTOBS=2/OBS=4 then select t=3..5.
    assert len(out) == 3
    assert out["FREQ"].iloc[-1] == pytest.approx(np.pi)


def test_where_obs_firstobs_and_optional_data_default(capsys):
    source = data_source("1 1 10\n2 2 20\n3 3 30\n4 4 40\n5 5 50\n6 6 60", "t y1 y2")
    ds = run_sas(
        source
        + """
proc spectra out=spec firstobs=2 obs=3;
  var y1 y2;
  where t > 1;
run;
"""
    )
    assert len(ds["spec"]) == 2
    report = capsys.readouterr().out
    assert "The SPECTRA Procedure" in report
    assert "N observations: 3" in report
    assert "Centered: no" in report
    assert "Spectral Estimates" in report


def test_print_only_does_not_create_an_output_dataset(capsys):
    ds = run_sas(
        PERIODIC
        + """
proc spectra data=src p coef;
  var y1 y2;
run;
"""
    )
    assert set(ds) == {"src"}
    report = capsys.readouterr().out
    assert "The SPECTRA Procedure" in report
    assert "N observations: 8" in report
    assert "Centered: no" in report
    # The preview is bounded even when OUT= is not requested.
    assert report.count("0.785398") <= 1


def test_repeated_runs_are_deterministic_and_preserve_series_order():
    source = PERIODIC + """
proc spectra data=src out=spec p coef;
  var y1 y2;
run;
"""
    first = run_sas(source)["spec"]
    second = run_sas(source)["spec"]
    pd.testing.assert_frame_equal(first, second)
    assert first["P_01"].to_numpy() == pytest.approx(second["P_01"].to_numpy())


@pytest.mark.parametrize(
    "statement, message",
    [
        ("output out=bad;", "OUTPUT"),
        ("weights 1 2 1;", "WEIGHTS"),
        ("class group;", "unsupported statement"),
        ("plot y1;", "unsupported statement"),
    ],
)
def test_unsupported_statements_are_compile_errors(statement, message):
    with pytest.raises(CodegenError, match=message):
        run_sas(PERIODIC + "proc spectra data=src; var y1 y2; " + statement + "run;")


@pytest.mark.parametrize("option", ["s", "cross", "a", "k", "ph", "altw", "whitetest", "mystery=1"])
def test_unsupported_options_are_compile_errors(option):
    with pytest.raises(CodegenError, match="unsupported option"):
        run_sas(PERIODIC + f"proc spectra data=src {option}; var y1 y2; run;")


def test_by_descending_and_malformed_var_are_rejected():
    with pytest.raises(CodegenError, match="DESCENDING"):
        run_sas(PERIODIC + "proc spectra data=src; by g descending; var y1 y2; run;")
    with pytest.raises(CodegenError, match="at least 2"):
        run_sas(PERIODIC + "proc spectra data=src; var y1; run;")
    with pytest.raises(CodegenError, match="at most 99"):
        names = " ".join(f"y{i}" for i in range(100))
        run_sas(PERIODIC + f"proc spectra data=src; var {names}; run;")


def test_dataset_option_restrictions_and_window_validation():
    with pytest.raises(CodegenError, match="dataset options"):
        run_sas(PERIODIC + "proc spectra data=src(keep=y1); var y1 y2; run;")
    with pytest.raises(CodegenError, match="OBS"):
        run_sas(PERIODIC + "proc spectra data=src(obs=0); var y1 y2; run;")
    with pytest.raises(CodegenError, match="FIRSTOBS"):
        run_sas(PERIODIC + "proc spectra data=src(firstobs=1.5); var y1 y2; run;")


def test_runtime_rejects_missing_nonfinite_nonnumeric_and_short_series():
    good = pd.DataFrame({"y1": [1.0, 2.0], "y2": [3.0, 4.0]})
    with pytest.raises(ValueError, match="missing"):
        _r.proc_spectra_periodogram(
            pd.DataFrame({"y1": [1.0, np.nan], "y2": [3.0, 4.0]}), ["y1", "y2"]
        )
    with pytest.raises(ValueError, match="infinite"):
        _r.proc_spectra_periodogram(
            pd.DataFrame({"y1": [1.0, np.inf], "y2": [3.0, 4.0]}), ["y1", "y2"]
        )
    with pytest.raises(ValueError, match="numeric"):
        _r.proc_spectra_periodogram(
            pd.DataFrame({"y1": [1.0, "oops"], "y2": [3.0, 4.0]}), ["y1", "y2"]
        )
    with pytest.raises(ValueError, match="at least 2 observations"):
        _r.proc_spectra_periodogram(good.iloc[:1], ["y1", "y2"])


def test_multiple_by_variables_are_supported_in_first_appearance_order():
    source = """
data src;
  input g1 $ g2 $ y1 y2;
  datalines;
b x 1 1
b x 2 2
a x 3 3
a x 4 4
b y 5 5
b y 6 6
a y 7 7
a y 8 8
;
run;
proc spectra data=src out=spec p;
  by g1 g2;
  var y1 y2;
run;
"""
    out = run_sas(source)["spec"]
    assert list(out[["g1", "g2"]].itertuples(index=False, name=None)) == [
        ("b", "x"), ("b", "x"), ("a", "x"), ("a", "x"),
        ("b", "y"), ("b", "y"), ("a", "y"), ("a", "y"),
    ]
    assert len(out) == 8

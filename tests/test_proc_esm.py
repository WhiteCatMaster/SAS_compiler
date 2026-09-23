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


# A roughly-flat series (small noise around a constant mean of 50),
# generated once with numpy.random.default_rng(42) and baked in as a
# literal so the test doesn't depend on numpy's RNG implementation
# staying stable across versions.
_FLAT_VALUES = [
    50.3047, 49.1733, 50.1718, 51.0608, 48.7915, 49.8519, 48.6242, 48.7207,
    49.0877, 48.5083, 49.8352, 50.6624, 50.5297, 51.4981, 51.5162, 50.2020,
    50.5102, 49.3982, 50.4572, 50.2701,
]

_FLAT_DATALINES = "\n".join(f"{v:.4f}" for v in _FLAT_VALUES)

DATA_FLAT = f"""
data src;
  input y;
  datalines;
{_FLAT_DATALINES}
;
run;
"""

# A clearly-trending series (deterministic linear trend plus small noise).
_TREND_VALUES = [
    10.2, 12.1, 13.8, 16.3, 17.9, 20.2, 21.8, 24.1, 25.9, 28.2,
    29.8, 32.3, 33.9, 36.2, 37.8, 40.3, 41.9, 44.2, 45.8, 48.3,
]

_TREND_DATALINES = "\n".join(f"{v:.4f}" for v in _TREND_VALUES)

DATA_TREND = f"""
data src;
  input y;
  datalines;
{_TREND_DATALINES}
;
run;
"""


def test_esm_simple_flat_series_forecast_is_sensible(capsys):
    src = DATA_FLAT + """
    proc esm data=src lead=5;
      var y;
    run;
    """
    ds = run_sas(src)
    assert "src" in ds
    captured = capsys.readouterr()
    assert "The ESM Procedure" in captured.out
    assert "Simple Exponential Smoothing" in captured.out


def test_esm_simple_flat_series_out_forecast_values_near_mean():
    src = DATA_FLAT + """
    proc esm data=src out=fcst lead=5;
      var y;
    run;
    """
    ds = run_sas(src)
    out = ds["fcst"]
    assert len(out) == 5
    assert list(out["_TIMEID_"]) == list(range(1, 6))
    assert "Forecast" in out.columns
    mean_val = sum(_FLAT_VALUES) / len(_FLAT_VALUES)
    # Simple exponential smoothing on a roughly-flat series should
    # forecast values close to the series' own mean, and (since there's
    # no trend component) the forecast should be flat across all periods.
    for v in out["Forecast"]:
        assert v == pytest.approx(mean_val, abs=3.0)
    assert out["Forecast"].nunique() == 1


def test_esm_additive_trend_continues_upward_trend():
    src = DATA_TREND + """
    proc esm data=src out=fcst lead=5 trend=additive;
      var y;
    run;
    """
    ds = run_sas(src)
    out = ds["fcst"]
    assert len(out) == 5
    # A clearly upward-trending series fit with TREND=ADDITIVE should
    # keep forecasting further increases.
    values = list(out["Forecast"])
    assert all(b > a for a, b in zip(values, values[1:]))
    assert values[0] > _TREND_VALUES[-1]


def test_esm_additive_trend_prints_beta(capsys):
    src = DATA_TREND + """
    proc esm data=src lead=3 trend=additive;
      var y;
    run;
    """
    run_sas(src)
    captured = capsys.readouterr()
    assert "Holt Linear" in captured.out
    assert "Smoothing beta" in captured.out


def test_esm_default_lead_is_one():
    src = DATA_FLAT + """
    proc esm data=src out=fcst;
      var y;
    run;
    """
    ds = run_sas(src)
    out = ds["fcst"]
    assert len(out) == 1
    assert list(out["_TIMEID_"]) == [1]


def test_esm_missing_var_raises():
    src = DATA_FLAT + """
    proc esm data=src lead=5;
    run;
    """
    with pytest.raises(CodegenError, match="VAR"):
        run_sas(src)


def test_esm_unknown_var_column_raises():
    src = DATA_FLAT + """
    proc esm data=src lead=5;
      var not_a_column;
    run;
    """
    with pytest.raises(ValueError, match="not a column"):
        run_sas(src)


def test_esm_too_few_observations_raises():
    src = """
    data short;
      input y;
      datalines;
    1
    ;
    run;
    proc esm data=short lead=3;
      var y;
    run;
    """
    with pytest.raises(ValueError, match="not enough observations"):
        run_sas(src)


def test_esm_too_few_observations_for_trend_raises():
    src = """
    data short;
      input y;
      datalines;
    1
    2
    ;
    run;
    proc esm data=short lead=3 trend=additive;
      var y;
    run;
    """
    with pytest.raises(ValueError, match="not enough observations"):
        run_sas(src)

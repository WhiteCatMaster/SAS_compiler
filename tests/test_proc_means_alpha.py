import pandas as pd
import pytest
from scipy import stats as scipy_stats

from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


_DATA = """
data src;
  input x;
  datalines;
1
2
3
4
5
;
run;
"""


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    code = generate(parse(expanded))
    namespace = {}
    exec(compile(code, "<test>", "exec"), namespace)
    return namespace["_DS"]


def expected_bounds(values, alpha=0.05):
    values = pd.Series(values, dtype=float)
    n = len(values)
    mean = values.mean()
    margin = (
        scipy_stats.t.ppf(1.0 - alpha / 2.0, n - 1)
        * values.std()
        / n ** 0.5
    )
    return mean - margin, mean + margin


def test_alpha_is_numeric_default_is_95_percent_and_affects_only_ci_stats():
    source = _DATA + """
    proc means data=src n mean std lclm uclm noprint;
      var x;
      output out=default_ci;
    run;
    proc means data=src alpha=0.05 n mean std lclm uclm noprint;
      var x;
      output out=explicit_95;
    run;
    proc means data=src alpha=+1e-1 n mean std lclm uclm noprint;
      var x;
      output out=custom_90;
    run;
    """
    datasets = run_sas(source)
    default = datasets["default_ci"].iloc[0]
    explicit = datasets["explicit_95"].iloc[0]
    custom = datasets["custom_90"].iloc[0]

    default_lo, default_hi = expected_bounds([1, 2, 3, 4, 5])
    custom_lo, custom_hi = expected_bounds([1, 2, 3, 4, 5], alpha=0.10)

    for statistic in ("x_n", "x_mean", "x_std"):
        assert explicit[statistic] == pytest.approx(default[statistic])
        assert custom[statistic] == pytest.approx(default[statistic])
    assert explicit["x_lclm"] == pytest.approx(default_lo)
    assert explicit["x_uclm"] == pytest.approx(default_hi)
    assert custom["x_lclm"] == pytest.approx(custom_lo)
    assert custom["x_uclm"] == pytest.approx(custom_hi)
    assert custom["x_lclm"] > default["x_lclm"]
    assert custom["x_uclm"] < default["x_uclm"]


@pytest.mark.parametrize("procedure", ["means", "SUMMARY"])
def test_alpha_is_supported_by_means_and_summary_aliases(procedure):
    source = _DATA + f"""
    proc {procedure} data=src alpha=0.20 lclm uclm noprint;
      var x;
      output out=stats;
    run;
    """
    row = run_sas(source)["stats"].iloc[0]
    lower, upper = expected_bounds([1, 2, 3, 4, 5], alpha=0.20)
    assert row["x_lclm"] == pytest.approx(lower)
    assert row["x_uclm"] == pytest.approx(upper)


@pytest.mark.parametrize(
    ("control", "expected_values"),
    [
        (
            "ways 0 1;",
            {
                (): [1, 2, 3, 4, 5, 6, 7, 8],
                ("x",): [1, 2, 3, 4],
                ("y",): [5, 6, 7, 8],
                ("p",): [1, 2, 5, 6],
                ("q",): [3, 4, 7, 8],
            },
        ),
        (
            "types a a*b;",
            {
                ("x",): [1, 2, 3, 4],
                ("y",): [5, 6, 7, 8],
                ("x", "p"): [1, 2],
                ("x", "q"): [3, 4],
                ("y", "p"): [5, 6],
                ("y", "q"): [7, 8],
            },
        ),
    ],
)
def test_alpha_preserves_class_types_and_ways_semantics(control, expected_values):
    source = """
    data src;
      input a $ b $ x;
      datalines;
    x p 1
    x p 2
    x q 3
    x q 4
    y p 5
    y p 6
    y q 7
    y q 8
    ;
    run;
    proc means data=src alpha=0.10 lclm uclm noprint;
      class a b;
      var x;
      types_or_ways
      output out=stats;
    run;
    """.replace("types_or_ways", control)
    output = run_sas(source)["stats"]

    assert len(output) == len(expected_values)
    for _, row in output.iterrows():
        combo = tuple(
            row[column] for column in ("a", "b") if pd.notna(row[column])
        )
        lower, upper = expected_bounds(expected_values[combo], alpha=0.10)
        assert row["x_lclm"] == pytest.approx(lower)
        assert row["x_uclm"] == pytest.approx(upper)


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("ALPHA=;", "requires a finite numeric value"),
        ("ALPHA=.", "requires a finite numeric value"),
        ("ALPHA=not_numeric", "must be finite and numeric"),
        ("ALPHA=NaN", "must be finite"),
        ("ALPHA=1e309", "must be finite"),
        ("ALPHA=0", "must be strictly between 0 and 1"),
        ("ALPHA=1", "must be strictly between 0 and 1"),
        ("ALPHA=-0.1", "must be strictly between 0 and 1"),
    ],
)
def test_alpha_rejects_missing_nonnumeric_nonfinite_and_out_of_range_values(
    option, message
):
    source = _DATA + f"""
    proc means data=src {option};
      var x;
      output out=stats;
    run;
    """
    with pytest.raises(CodegenError, match=message):
        run_sas(source)

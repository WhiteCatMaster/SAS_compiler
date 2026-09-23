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


# x is fully observed, y = 2*x + 1 with a few missing values and a small
# amount of noise on the observed rows -- a clear linear relationship for
# the regression-imputation model to pick up.
DATA_XY = """
data src;
  input x y;
  datalines;
1 3.1
2 4.9
3 7.2
4 8.8
5 11.1
6 .
7 15.2
8 .
9 19.0
10 21.1
;
run;
"""


def test_mi_imputed_values_cluster_around_regression_prediction(capsys):
    src = DATA_XY + """
    proc mi data=src out=imputed nimpute=5 seed=42;
      var x y;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    imputed = ds["imputed"]

    assert "The MI Procedure" in out
    assert "Missing Data Patterns" in out
    assert "NIMPUTE=5" in out
    assert "SEED=42" in out

    # Row 6 (x=6) is missing y in every copy; true relationship y ~= 2x+1 = 13.
    row6 = imputed[(imputed["x"] == 6)]
    assert len(row6) == 5
    y_vals = row6["y"].to_numpy()
    # Values should cluster reasonably close to the regression prediction...
    assert abs(y_vals.mean() - 13.0) < 3.0
    # ...but not all be identical -- genuine imputation-to-imputation
    # variability is the whole point of *multiple* imputation.
    assert len(set(y_vals.round(6))) > 1


def test_mi_output_row_count_is_nimpute_times_input(capsys):
    src = DATA_XY + """
    proc mi data=src out=imputed nimpute=5 seed=1;
      var x y;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()
    imputed = ds["imputed"]
    assert len(imputed) == 5 * 10


def test_mi_imputation_column_takes_values_1_through_m(capsys):
    src = DATA_XY + """
    proc mi data=src out=imputed nimpute=4 seed=1;
      var x y;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()
    imputed = ds["imputed"]
    assert list(imputed["_Imputation_"].unique()) == [1, 2, 3, 4]
    assert (imputed.groupby("_Imputation_").size() == 10).all()


def test_mi_observed_values_identical_and_unchanged_across_copies(capsys):
    src = DATA_XY + """
    proc mi data=src out=imputed nimpute=5 seed=3;
      var x y;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()
    imputed = ds["imputed"]

    # x has no missing values at all -- identical across every copy.
    for imp in range(1, 6):
        copy = imputed[imputed["_Imputation_"] == imp].reset_index(drop=True)
        assert list(copy["x"]) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    # y's observed rows (everything but x=6, x=8) are unchanged across copies.
    observed_rows = imputed[imputed["x"].isin([1, 2, 3, 4, 5, 7, 9, 10])]
    for x_val, group in observed_rows.groupby("x"):
        assert group["y"].nunique() == 1


def test_mi_default_nimpute_is_five(capsys):
    src = DATA_XY + """
    proc mi data=src out=imputed seed=5;
      var x y;
    run;
    """
    ds = run_sas(src)
    out = capsys.readouterr().out
    assert "NIMPUTE=5" in out
    assert len(ds["imputed"]) == 5 * 10


def test_mi_single_var_column_falls_back_to_mean_std_draws(capsys):
    # Only one VAR column -- no other VAR predictor is available, so the
    # fallback mean/std draw path must be used.
    src = """
    data src;
      input y;
      datalines;
    10
    12
    11
    .
    9
    13
    .
    10
    ;
    run;
    proc mi data=src out=imputed nimpute=5 seed=7;
      var y;
    run;
    """
    ds = run_sas(src)
    capsys.readouterr()
    imputed = ds["imputed"]

    observed = [10, 12, 11, 9, 13, 10]
    mean_obs = sum(observed) / len(observed)

    # Rows 4 and 7 (1-based) are the missing ones (index 3 and 6, 0-based,
    # within each imputation's 8-row block).
    all_missing_vals = []
    for imp in range(1, 6):
        copy = imputed[imputed["_Imputation_"] == imp].reset_index(drop=True)
        all_missing_vals.append(copy.loc[3, "y"])
        all_missing_vals.append(copy.loc[6, "y"])
    # Draws should cluster around the observed mean and vary across copies.
    assert abs(sum(all_missing_vals) / len(all_missing_vals) - mean_obs) < 5.0
    assert len(set(round(v, 6) for v in all_missing_vals)) > 1


def test_mi_seed_reproducibility():
    src1 = DATA_XY + """
    proc mi data=src out=imputed nimpute=5 seed=99;
      var x y;
    run;
    """
    ds1 = run_sas(src1)

    src2 = DATA_XY + """
    proc mi data=src out=imputed nimpute=5 seed=99;
      var x y;
    run;
    """
    ds2 = run_sas(src2)

    assert ds1["imputed"]["y"].to_numpy() == pytest.approx(ds2["imputed"]["y"].to_numpy())
    assert list(ds1["imputed"]["_Imputation_"]) == list(ds2["imputed"]["_Imputation_"])


def test_mi_requires_var_statement():
    src = DATA_XY + """
    proc mi data=src out=imputed nimpute=5 seed=1;
    run;
    """
    with pytest.raises(CodegenError, match="VAR"):
        run_sas(src)


def test_mi_requires_out():
    src = DATA_XY + """
    proc mi data=src nimpute=5 seed=1;
      var x y;
    run;
    """
    with pytest.raises(CodegenError, match="OUT="):
        run_sas(src)

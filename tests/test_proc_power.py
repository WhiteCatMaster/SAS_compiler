import math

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


def test_twosamplemeans_solve_power_matches_statsmodels(capsys):
    from statsmodels.stats.power import TTestIndPower

    expected_power = TTestIndPower().power(
        effect_size=5 / 10, nobs1=64, alpha=0.05, ratio=1.0, alternative="two-sided"
    )
    src = """
    proc power;
      twosamplemeans meandiff=5 stddev=10 npergroup=64 power=. alpha=0.05 sides=2;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The POWER Procedure" in out
    assert "Two-Sample t-Test" in out
    assert f"{expected_power:.4f}" in out


def test_twosamplemeans_solve_npergroup_matches_statsmodels(capsys):
    from statsmodels.stats.power import TTestIndPower

    raw_n = TTestIndPower().solve_power(
        effect_size=5 / 10, power=0.8, alpha=0.05, ratio=1.0, alternative="two-sided"
    )
    expected_n = math.ceil(raw_n)
    src = """
    proc power;
      twosamplemeans meandiff=5 stddev=10 npergroup=. power=0.8 alpha=0.05 sides=2;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Solving for N per Group" in out
    assert str(expected_n) in out


def test_twosamplemeans_default_alpha_and_sides(capsys):
    # ALPHA=/SIDES= omitted -> default to 0.05 / 2 (real SAS's own defaults).
    src = """
    proc power out=work.pw;
      twosamplemeans meandiff=5 stddev=10 npergroup=64 power=.;
    run;
    """
    ds = run_sas(src)
    row = ds["pw"].iloc[0]
    assert row["Alpha"] == pytest.approx(0.05)
    assert row["Sides"] == 2


def test_onesamplemeans_solve_power(capsys):
    from statsmodels.stats.power import TTestPower

    expected_power = TTestPower().power(
        effect_size=0.5, nobs=34, alpha=0.05, alternative="two-sided"
    )
    src = """
    proc power;
      onesamplemeans meandiff=0.5 stddev=1 ntotal=34 power=. alpha=0.05;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "The POWER Procedure" in out
    assert "One-Sample t-Test" in out
    assert f"{expected_power:.4f}" in out


def test_onesamplemeans_solve_ntotal(capsys):
    from statsmodels.stats.power import TTestPower

    raw_n = TTestPower().solve_power(
        effect_size=0.5, power=0.8, alpha=0.05, alternative="two-sided"
    )
    expected_n = math.ceil(raw_n)
    src = """
    proc power;
      onesamplemeans meandiff=0.5 stddev=1 ntotal=. power=0.8 alpha=0.05;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Solving for N Total" in out
    assert str(expected_n) in out


def test_out_dataset_has_inputs_and_solved_value(capsys):
    src = """
    proc power out=work.results;
      twosamplemeans meandiff=5 stddev=10 npergroup=64 power=. alpha=0.05 sides=2;
    run;
    """
    ds = run_sas(src)
    assert "results" in ds
    row = ds["results"].iloc[0]
    assert row["MeanDiff"] == pytest.approx(5.0)
    assert row["StdDev"] == pytest.approx(10.0)
    assert row["NPerGroup"] == 64
    assert row["Sides"] == 2
    assert row["Power"] == pytest.approx(0.8015, abs=1e-3)


def test_onesamplemeans_out_dataset(capsys):
    src = """
    proc power out=work.o1;
      onesamplemeans meandiff=0.5 stddev=1 ntotal=34 power=. alpha=0.05;
    run;
    """
    ds = run_sas(src)
    row = ds["o1"].iloc[0]
    assert row["NTotal"] == 34
    assert row["Power"] == pytest.approx(0.8078, abs=1e-3)


def test_one_sided_test_changes_power(capsys):
    # SIDES=1 (one-sided) should give higher power than SIDES=2 for the
    # same inputs, since a one-sided test has a less stringent critical
    # region on the tested direction.
    src_two = """
    proc power out=work.two;
      twosamplemeans meandiff=5 stddev=10 npergroup=64 power=. alpha=0.05 sides=2;
    run;
    """
    src_one = """
    proc power out=work.one;
      twosamplemeans meandiff=5 stddev=10 npergroup=64 power=. alpha=0.05 sides=1;
    run;
    """
    ds1 = run_sas(src_two)
    ds2 = run_sas(src_one)
    p_two = ds1["two"].iloc[0]["Power"]
    p_one = ds2["one"].iloc[0]["Power"]
    assert p_one > p_two


def test_unsupported_analysis_statement_raises_codegen_error():
    src = """
    proc power;
      onewayanova groupmeans = 1 2 3 stddev=1 npergroup=. power=0.8;
    run;
    """
    with pytest.raises(CodegenError, match="ONEWAYANOVA"):
        run_sas(src)


def test_both_missing_raises_codegen_error():
    src = """
    proc power;
      twosamplemeans meandiff=5 stddev=10 npergroup=. power=.;
    run;
    """
    with pytest.raises(CodegenError, match="exactly one"):
        run_sas(src)


def test_neither_missing_raises_codegen_error():
    src = """
    proc power;
      twosamplemeans meandiff=5 stddev=10 npergroup=64 power=0.8;
    run;
    """
    with pytest.raises(CodegenError, match="exactly one"):
        run_sas(src)


def test_no_analysis_statement_raises_codegen_error():
    src = """
    proc power;
    run;
    """
    with pytest.raises(CodegenError, match="requires an analysis statement"):
        run_sas(src)


def test_parenthesized_option_list_raises_codegen_error():
    src = """
    proc power;
      twosamplemeans groupmeans=(10 12) stddev=10 npergroup=. power=0.8;
    run;
    """
    with pytest.raises(CodegenError, match="not supported"):
        run_sas(src)


def test_unknown_option_raises_codegen_error():
    src = """
    proc power;
      twosamplemeans meandiff=5 stddev=10 npergroup=. power=0.8 bogus=1;
    run;
    """
    with pytest.raises(CodegenError, match="BOGUS"):
        run_sas(src)

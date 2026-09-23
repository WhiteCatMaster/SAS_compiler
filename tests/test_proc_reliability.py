import numpy as np
import pytest
from scipy import stats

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


def _datalines_for(values) -> str:
    return "\n".join(f"{v:.6f}" for v in values) + "\n;\n"


def test_reliability_weibull_no_censoring_recovers_known_parameters(capsys):
    # Simulate from a known Weibull(shape=2.0, scale=10.0) with no censoring
    # and check the MLE recovers parameters reasonably close to the truth.
    rng = np.random.default_rng(42)
    true_shape, true_scale = 2.0, 10.0
    times = stats.weibull_min.rvs(true_shape, scale=true_scale, size=500, random_state=rng)

    src = "data surv;\n  input t;\n  datalines;\n" + _datalines_for(times) + """
    run;
    proc reliability data=surv distribution=weibull;
      var t;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "The RELIABILITY Procedure" in out
    assert "Distribution: Weibull" in out
    assert "Total observations: 500    Events: 500    Censored: 0" in out

    lines = out.splitlines()
    shape_line = next(l for l in lines if l.strip().startswith("Shape:"))
    scale_line = next(l for l in lines if l.strip().startswith("Scale:"))
    got_shape = float(shape_line.split(":")[1].split()[0])
    got_scale = float(scale_line.split(":")[1].split()[0])

    assert got_shape == pytest.approx(true_shape, rel=0.15)
    assert got_scale == pytest.approx(true_scale, rel=0.15)

    assert "Estimated Mean Life" in out
    assert "Estimated Median Life" in out


def test_reliability_censoring_pushes_fitted_life_upward(capsys):
    # Simulate Weibull(shape=1.5, scale=20) failure times, then censor every
    # observation past a fixed threshold (as if the study ended there).
    # Ignoring the true (uncensored) failure times downstream of the
    # threshold and just fitting on the censored data should produce a
    # LARGER fitted mean/median life than fitting on the same sample
    # treated as if every observation were an observed failure (which
    # biases the estimate low, since the long survivors get truncated to
    # look like early "failures" at the censoring time).
    rng = np.random.default_rng(7)
    true_shape, true_scale = 1.5, 20.0
    raw_times = stats.weibull_min.rvs(true_shape, scale=true_scale, size=400, random_state=rng)
    censor_time = 15.0
    observed_times = np.minimum(raw_times, censor_time)
    censor_flag = (raw_times > censor_time).astype(int)  # 1 = censored

    lines = [f"{t:.6f} {c}" for t, c in zip(observed_times, censor_flag)]
    datalines = "\n".join(lines) + "\n;\n"

    src_censored = "data surv;\n  input t c;\n  datalines;\n" + datalines + """
    run;
    proc reliability data=surv distribution=weibull;
      var t;
      censor(1)=c;
    run;
    """
    run_sas(src_censored)
    out_censored = capsys.readouterr().out
    assert "Censored:" in out_censored
    n_censored = int(censor_flag.sum())
    assert n_censored > 0
    assert f"Censored: {n_censored}" in out_censored

    mean_line = next(l for l in out_censored.splitlines() if l.startswith("Estimated Mean Life"))
    mean_censored = float(mean_line.split(":")[1])

    # Same observed times, but naively treated as if every one were an
    # observed failure (i.e. ignoring the censoring information entirely).
    src_naive = "data surv2;\n  input t;\n  datalines;\n" + _datalines_for(observed_times) + """
    run;
    proc reliability data=surv2 distribution=weibull;
      var t;
    run;
    """
    run_sas(src_naive)
    out_naive = capsys.readouterr().out
    mean_line_naive = next(l for l in out_naive.splitlines() if l.startswith("Estimated Mean Life"))
    mean_naive = float(mean_line_naive.split(":")[1])

    assert mean_censored > mean_naive


def test_reliability_exponential_fits_without_error(capsys):
    rng = np.random.default_rng(3)
    true_mean = 25.0
    times = stats.expon.rvs(scale=true_mean, size=300, random_state=rng)

    src = "data surv;\n  input t;\n  datalines;\n" + _datalines_for(times) + """
    run;
    proc reliability data=surv distribution=exponential;
      var t;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "Distribution: Exponential" in out
    scale_line = next(l for l in out.splitlines() if l.strip().startswith("Scale (Mean):"))
    got_scale = float(scale_line.split(":")[1].split()[0])
    assert got_scale == pytest.approx(true_mean, rel=0.2)


def test_reliability_lognormal_fits_without_error(capsys):
    rng = np.random.default_rng(11)
    true_s, true_scale = 0.5, 15.0
    times = stats.lognorm.rvs(true_s, scale=true_scale, size=300, random_state=rng)

    src = "data surv;\n  input t;\n  datalines;\n" + _datalines_for(times) + """
    run;
    proc reliability data=surv distribution=lognormal;
      var t;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out

    assert "Distribution: Lognormal" in out
    shape_line = next(l for l in out.splitlines() if l.strip().startswith("Shape:"))
    scale_line = next(l for l in out.splitlines() if l.strip().startswith("Scale:"))
    got_s = float(shape_line.split(":")[1].split()[0])
    got_scale = float(scale_line.split(":")[1].split()[0])
    assert got_s == pytest.approx(true_s, rel=0.3)
    assert got_scale == pytest.approx(true_scale, rel=0.3)


def test_reliability_defaults_to_weibull_when_distribution_omitted(capsys):
    rng = np.random.default_rng(1)
    times = stats.weibull_min.rvs(2.0, scale=10.0, size=100, random_state=rng)
    src = "data surv;\n  input t;\n  datalines;\n" + _datalines_for(times) + """
    run;
    proc reliability data=surv;
      var t;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Distribution: Weibull" in out


def test_reliability_missing_var_statement_raises_clear_error():
    src = """
    data surv;
      input t;
      datalines;
    1
    2
    3
    ;
    run;
    proc reliability data=surv distribution=weibull;
    run;
    """
    expanded = MacroProcessor().expand(src)
    prog = parse(expanded)
    with pytest.raises(CodegenError, match="VAR statement"):
        generate(prog)


def test_reliability_unsupported_distribution_raises_clear_error():
    src = """
    data surv;
      input t;
      datalines;
    1
    2
    3
    ;
    run;
    proc reliability data=surv distribution=gamma;
      var t;
    run;
    """
    expanded = MacroProcessor().expand(src)
    prog = parse(expanded)
    with pytest.raises(CodegenError, match="(?i)gamma"):
        generate(prog)

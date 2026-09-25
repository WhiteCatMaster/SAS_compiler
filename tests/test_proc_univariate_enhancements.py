"""Tests for PROC UNIVARIATE enhancements: Cramer-von Mises,
Anderson-Darling normality tests, and HISTOGRAM statement."""
import os
import re

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    exec(compile(code, "<test>", "exec"), g)
    return g["_DS"]


def run_sas_capture(source: str) -> str:
    import io, contextlib
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    buf = io.StringIO()
    g = {}
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<test>", "exec"), g)
    return buf.getvalue()


def _normal_data(n=30, seed=0):
    import numpy as np
    rng = np.random.RandomState(seed)
    vals = rng.normal(0, 1, n)
    lines = "\n".join(str(v) for v in vals)
    return f"""
    data src;
      input x;
      datalines;
{lines}
    ;
    run;
    """


def test_univariate_normality_includes_cvm_and_ad(capsys):
    src = _normal_data(50) + """
    proc univariate data=src;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Tests for Normality" in out
    assert "Shapiro-Wilk" in out
    assert "Kolmogorov-Smirnov" in out
    assert "Cramer-von Mises" in out
    assert "Anderson-Darling" in out


def test_univariate_cvm_and_ad_with_small_n(capsys):
    src = """
    data src;
      input x;
      datalines;
1
2
    ;
    run;
    proc univariate data=src;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    # Shapiro requires N>=3, so should say not computed; CvM/AD should still compute for N=2.
    assert "Shapiro-Wilk       not computed (N < 3)" in out
    assert "Cramer-von Mises" in out
    assert "Anderson-Darling" in out


def test_univariate_zero_variance_not_computed(capsys):
    src = """
    data src;
      input x;
      datalines;
5
5
5
5
5
    ;
    run;
    proc univariate data=src;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    assert "Cramer-von Mises   not computed (zero variance)" in out
    assert "Anderson-Darling   not computed (zero variance)" in out


def test_univariate_histogram_creates_png(tmp_path):
    # Use tmp_path for output isolation: PROC UNIVARIATE HISTOGRAM writes to
    # univariate_1.png in current working directory, so chdir there.
    import pathlib, os
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        src = _normal_data(30) + """
        proc univariate data=src;
          var x;
          histogram x;
        run;
        """
        run_sas(src)
        assert (tmp_path / "univariate_1.png").exists()
        assert (tmp_path / "univariate_1.png").stat().st_size > 0
    finally:
        os.chdir(cwd)


def test_univariate_histogram_normal_overlay(tmp_path):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        src = _normal_data(30) + """
        proc univariate data=src;
          var x;
          histogram x / normal;
        run;
        """
        out = run_sas_capture(src)
        assert (tmp_path / "univariate_1.png").exists()
        assert "HISTOGRAM" in out
    finally:
        os.chdir(cwd)


def test_univariate_histogram_rejects_unsupported_distribution():
    src = _normal_data(10) + """
    proc univariate data=src;
      var x;
      histogram x / weibull;
    run;
    """
    with pytest.raises(CodegenError, match="only supports / NORMAL"):
        run_sas(src)


def test_univariate_histogram_requires_variable():
    src = _normal_data(10) + """
    proc univariate data=src;
      var x;
      histogram;
    run;
    """
    with pytest.raises(CodegenError, match="requires a variable name"):
        run_sas(src)


def test_univariate_cvm_ad_output_format(capsys):
    src = _normal_data(40, seed=1) + """
    proc univariate data=src;
      var x;
    run;
    """
    run_sas(src)
    out = capsys.readouterr().out
    # Check format: W-Sq=... and A-Sq=...
    assert re.search(r"Cramer-von Mises\s+W-Sq=\d+\.\d+\s+Pr > W-Sq=\d+\.\d+", out)
    assert re.search(r"Anderson-Darling\s+A-Sq=\d+\.\d+\s+Pr > A-Sq=\d+\.\d+", out)

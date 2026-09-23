"""Tests for PROC STEPDISC (stepwise discriminant variable selection via
Wilks' Lambda, computed directly from group/overall scatter matrices)."""
import contextlib
import io

import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError


def run_and_capture(source: str) -> str:
    """Compile and execute SAS source, returning captured stdout."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    code = generate(prog)
    g = {}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<test>", "exec"), g)
    return buf.getvalue()


def _separating_and_noise_src() -> str:
    # x1/x2 strongly separate group A from group B; noise1/noise2 are
    # pure random noise (same distribution regardless of group), so
    # they should not get selected before x1/x2, if at all.
    import random
    random.seed(0)
    rows = []
    for i in range(20):
        rows.append((1.0 + 0.1 * (i % 5), 2.0 + 0.1 * (i % 3),
                      random.uniform(-5, 5), random.uniform(-5, 5), "A"))
    for i in range(20):
        rows.append((20.0 + 0.1 * (i % 5), 21.0 + 0.1 * (i % 3),
                      random.uniform(-5, 5), random.uniform(-5, 5), "B"))
    lines = "\n".join(f"{x1} {x2} {n1} {n2} {g}" for x1, x2, n1, n2, g in rows)
    return f"""
    data pts;
      input x1 x2 noise1 noise2 grp $;
      datalines;
{lines}
    ;
    run;
    proc stepdisc data=pts;
      class grp;
      var x1 x2 noise1 noise2;
    run;
    """


def test_stepdisc_selects_separating_variables_first():
    src = _separating_and_noise_src()
    out = run_and_capture(src)

    assert "The STEPDISC Procedure" in out
    assert "Stepwise Selection: Forward" in out
    assert "Selected Variables" in out

    # One of the two separating variables should be entered at step 1.
    lines = [l for l in out.splitlines() if l.strip().startswith("1 ")]
    assert lines, f"expected a step-1 log line in:\n{out}"
    assert ("x1" in lines[0]) or ("x2" in lines[0])


def test_stepdisc_step_log_has_decreasing_wilks_lambda():
    src = _separating_and_noise_src()
    out = run_and_capture(src)

    # Parse the step log lines: "<step>  <var><spaces><lambda>"
    lambdas = []
    in_table = False
    for line in out.splitlines():
        if line.strip().startswith("Step"):
            in_table = True
            continue
        if in_table:
            stripped = line.strip()
            if not stripped:
                break
            parts = stripped.split()
            lambdas.append(float(parts[-1]))

    assert len(lambdas) >= 1
    # Wilks' Lambda should strictly decrease (or stay flat) at each
    # successive step, since each step only adds a variable that
    # improves (decreases) it.
    for prev, cur in zip(lambdas, lambdas[1:]):
        assert cur <= prev + 1e-9


def test_stepdisc_noise_only_variables_may_be_excluded():
    # With only noise variables (no real separation), forward selection
    # should select few or no variables since Lambda won't improve much.
    import random
    random.seed(1)
    rows = []
    for i in range(15):
        rows.append((random.uniform(-5, 5), random.uniform(-5, 5), "A"))
    for i in range(15):
        rows.append((random.uniform(-5, 5), random.uniform(-5, 5), "B"))
    lines = "\n".join(f"{n1} {n2} {g}" for n1, n2, g in rows)
    src = f"""
    data pts;
      input noise1 noise2 grp $;
      datalines;
{lines}
    ;
    run;
    proc stepdisc data=pts;
      class grp;
      var noise1 noise2;
    run;
    """
    out = run_and_capture(src)
    assert "The STEPDISC Procedure" in out
    # Either no variables entered, or at most both (can't assert exact
    # count with random data), but the report must still render cleanly.
    assert "Selected Variables" in out


def test_stepdisc_requires_class_statement():
    src = """
    data pts;
      input x1 x2;
      datalines;
    1 2
    2 1
    3 3
    ;
    run;
    proc stepdisc data=pts;
      var x1 x2;
    run;
    """
    with pytest.raises(CodegenError):
        prog = parse(MacroProcessor().expand(src))
        generate(prog)


def test_stepdisc_requires_var_statement():
    src = """
    data pts;
      input x1 x2 grp $;
      datalines;
    1 2 A
    2 1 B
    ;
    run;
    proc stepdisc data=pts;
      class grp;
    run;
    """
    with pytest.raises(CodegenError):
        prog = parse(MacroProcessor().expand(src))
        generate(prog)


def test_stepdisc_requires_at_least_two_var_candidates():
    src = """
    data pts;
      input x1 grp $;
      datalines;
    1 A
    2 B
    ;
    run;
    proc stepdisc data=pts;
      class grp;
      var x1;
    run;
    """
    with pytest.raises(CodegenError):
        prog = parse(MacroProcessor().expand(src))
        generate(prog)


def test_stepdisc_method_backward_raises_compile_error():
    src = """
    data pts;
      input x1 x2 grp $;
      datalines;
    1 2 A
    2 1 A
    20 21 B
    21 20 B
    ;
    run;
    proc stepdisc data=pts method=backward;
      class grp;
      var x1 x2;
    run;
    """
    with pytest.raises(CodegenError):
        prog = parse(MacroProcessor().expand(src))
        generate(prog)


def test_stepdisc_method_stepwise_raises_compile_error():
    src = """
    data pts;
      input x1 x2 grp $;
      datalines;
    1 2 A
    2 1 A
    20 21 B
    21 20 B
    ;
    run;
    proc stepdisc data=pts method=stepwise;
      class grp;
      var x1 x2;
    run;
    """
    with pytest.raises(CodegenError):
        prog = parse(MacroProcessor().expand(src))
        generate(prog)


def test_stepdisc_single_class_level_raises_clear_error():
    src = """
    data pts;
      input x1 x2 grp $;
      datalines;
    1 2 A
    2 1 A
    1.5 1.5 A
    2.5 2 A
    ;
    run;
    proc stepdisc data=pts;
      class grp;
      var x1 x2;
    run;
    """
    with pytest.raises(RuntimeError):
        prog = parse(MacroProcessor().expand(src))
        code = generate(prog)
        g = {}
        exec(compile(code, "<test>", "exec"), g)

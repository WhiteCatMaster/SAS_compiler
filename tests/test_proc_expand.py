import math

import pytest

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS source, returning the generated WORK library."""
    expanded = MacroProcessor().expand(source)
    program = parse(expanded)
    code = generate(program)
    namespace: dict = {}
    exec(compile(code, "<test>", "exec"), namespace)
    return namespace["_DS"]


def data_step(rows: str, variables: str = "t y") -> str:
    return f"""
    data src;
      input {variables};
      datalines;
    {rows}
    ;
    run;
    """


def test_proc_expand_linear_interpolates_and_registers_out():
    ds = run_sas(
        data_step("1 10\n3 20\n5 30")
        + """
        proc expand data=src out=expanded method=linear delta=1;
          id t;
          var y;
        run;
        """
    )

    out = ds["expanded"]
    assert list(out["t"]) == pytest.approx([1, 2, 3, 4, 5])
    assert list(out["y"]) == pytest.approx([10, 15, 20, 25, 30])
    # OUT= must not mutate DATA=.
    assert "expanded" not in ds["src"].columns
    assert list(ds["src"]["t"]) == pytest.approx([1, 3, 5])


def test_proc_expand_default_method_and_delta_are_useful_defaults(capsys):
    ds = run_sas(
        data_step("1 10\n2 20\n4 40")
        + """
        proc expand data=src out=expanded;
          id t;
          var y;
        run;
        """
    )

    # The compiler's documented default is LINEAR, with DELTA inferred from
    # the median positive input spacing (1.5 for spacings 1 and 2).
    out = ds["expanded"]
    assert list(out["t"]) == pytest.approx([1, 2.5, 4])
    assert list(out["y"]) == pytest.approx([10, 25, 40])
    report = capsys.readouterr().out
    assert "The EXPAND Procedure" in report
    assert "Method: LINEAR" in report
    assert "DELTA: inferred" in report


def test_proc_expand_step_method_carries_the_previous_value():
    ds = run_sas(
        data_step("1 10\n3 20\n5 30")
        + """
        proc expand data=src out=expanded method=step delta=1;
          id t;
          var y;
        run;
        """
    )
    assert list(ds["expanded"]["y"]) == pytest.approx([10, 10, 20, 20, 30])


def test_proc_expand_natural_spline_method_interpolates_nonlinear_data():
    ds = run_sas(
        data_step("0 0\n1 1\n2 4\n3 9", "t y")
        + """
        proc expand data=src out=expanded method=spline delta=0.5;
          id t;
          var y;
        run;
        """
    )["expanded"]
    # A natural spline passes through every knot and remains continuous;
    # unlike a piecewise linear method it bends between the interior knots.
    assert ds["y"].iloc[::2].to_numpy() == pytest.approx([0, 1, 4, 9])
    assert ds["y"].iloc[3] != pytest.approx(2.0)


def test_proc_expand_join_is_a_linear_alias():
    ds = run_sas(
        data_step("1 10\n3 20")
        + """
        proc expand data=src out=expanded method=join delta=1;
          id t;
          var y;
        run;
        """
    )["expanded"]
    assert list(ds["y"]) == pytest.approx([10, 15, 20])


def test_proc_expand_none_does_not_fill_generated_ids():
    ds = run_sas(
        data_step("1 10\n3 20")
        + """
        proc expand data=src out=expanded method=none delta=1;
          id t;
          var y;
        run;
        """
    )["expanded"]
    assert list(ds["y"][0::2]) == pytest.approx([10, 20])
    assert ds["y"].iloc[1::2].isna().all()


def test_proc_expand_extrapolation_is_opt_in_and_limit_is_bounded():
    source = data_step("2 20\n4 40")
    interpolated = run_sas(
        source
        + """
        proc expand data=src out=inside method=linear delta=1;
          id t;
          var y;
        run;
        """
    )["inside"]
    assert list(interpolated["t"]) == pytest.approx([2, 3, 4])
    assert list(interpolated["y"]) == pytest.approx([20, 30, 40])

    # LIMIT= is a bounded-extrapolation shorthand: two DELTA steps are added
    # on each side of the observed range.
    extrapolated = run_sas(
        source
        + """
        proc expand data=src out=outside method=linear delta=1 limit=2;
          id t;
          var y;
        run;
        """
    )["outside"]
    assert list(extrapolated["t"]) == pytest.approx([0, 1, 2, 3, 4, 5, 6])
    assert list(extrapolated["y"]) == pytest.approx([0, 10, 20, 30, 40, 50, 60])


def test_proc_expand_extrapolate_without_limit_uses_one_step():
    ds = run_sas(
        data_step("1 10\n3 30")
        + """
        proc expand data=src out=expanded method=linear delta=1 extrapolate;
          id t;
          var y;
        run;
        """
    )["expanded"]
    assert list(ds["t"]) == pytest.approx([0, 1, 2, 3, 4])
    assert list(ds["y"]) == pytest.approx([0, 10, 20, 30, 40])


def test_proc_expand_missing_values_are_interpolated_only_when_defined():
    ds = run_sas(
        data_step("1 10\n2 .\n3 30")
        + """
        proc expand data=src out=expanded method=linear delta=1;
          id t;
          var y;
        run;
        """
    )["expanded"]
    assert list(ds["y"]) == pytest.approx([10, 20, 30])

    # With no valid value on the leading side and no EXTRAPOLATE, the result
    # remains missing rather than being silently back-filled.
    edge = run_sas(
        data_step("1 .\n3 30")
        + """
        proc expand data=src out=expanded method=linear delta=1;
          id t;
          var y;
        run;
        """
    )["expanded"]
    assert math.isnan(edge["y"].iloc[0])
    assert math.isnan(edge["y"].iloc[1])
    assert edge["y"].iloc[2] == pytest.approx(30)


def test_proc_expand_multiple_variables_and_convert_rename():
    ds = run_sas(
        data_step("1 10 100\n3 20 200\n5 30 300", "t y z")
        + """
        proc expand data=src out=expanded method=linear delta=1;
          id t;
          convert y=y_fill z=z_fill / method=linear;
        run;
        """
    )["expanded"]
    assert list(ds["y_fill"]) == pytest.approx([10, 15, 20, 25, 30])
    assert list(ds["z_fill"]) == pytest.approx([100, 150, 200, 250, 300])
    # CONVERT= does not discard the original source columns.
    assert "y" in ds.columns and "z" in ds.columns


def test_proc_expand_by_groups_are_processed_independently():
    ds = run_sas(
        data_step("a 1 10\na 3 20\nb 1 100\nb 3 200", "g $ t y")
        + """
        proc expand data=src out=expanded delta=1;
          id t;
          by g;
          var y;
        run;
        """
    )["expanded"]
    assert list(ds["g"]) == ["a", "a", "a", "b", "b", "b"]
    assert list(ds["y"]) == pytest.approx([10, 15, 20, 100, 150, 200])


def test_proc_expand_requires_explicit_data_and_out():
    with pytest.raises(CodegenError, match="DATA="):
        run_sas(
            data_step("1 10\n3 20")
            + "proc expand out=expanded delta=1; id t; var y; run;"
        )
    with pytest.raises(CodegenError, match="OUT="):
        run_sas(
            data_step("1 10\n3 20")
            + "proc expand data=src delta=1; id t; var y; run;"
        )


def test_proc_expand_rejects_unsupported_syntax_and_options():
    cases = [
        (
            "proc expand data=src out=expanded method=aggregate; id t; var y; run;",
            "unsupported METHOD",
        ),
        (
            "proc expand data=src out=expanded method=spline(notaknot); id t; var y; run;",
            "constrained METHOD",
        ),
        (
            "proc expand data=src out=expanded from=day; id t; var y; run;",
            "unsupported option",
        ),
        (
            "proc expand data=src out=expanded; id t interval=day; var y; run;",
            "INTERVAL",
        ),
        (
            "proc expand data=src out=expanded; id t extra; var y; run;",
            "ID",
        ),
        (
            "proc expand data=src out=expanded; id t; var y; observed=beginning; run;",
            "unsupported statement",
        ),
        (
            "proc expand data=src out=expanded; id t; convert y / observed=beginning; run;",
            "CONVERT option",
        ),
    ]
    for statement, message in cases:
        with pytest.raises(CodegenError, match=message):
            run_sas(data_step("1 10\n3 20") + statement)


def test_proc_expand_rejects_invalid_id_and_numeric_series_at_runtime():
    with pytest.raises(ValueError, match="ID variable"):
        run_sas(
            data_step("1 10\n1 20")
            + "proc expand data=src out=expanded; id t; var y; run;"
        )
    with pytest.raises(ValueError, match="nonmissing"):
        run_sas(
            data_step("1 bad\n3 20", "t y $")
            + "proc expand data=src out=expanded; id t; var y; run;"
        )
    with pytest.raises(ValueError, match="ID variable"):
        run_sas(
            data_step("1 10\n. 20")
            + "proc expand data=src out=expanded; id t; var y; run;"
        )


def test_proc_expand_rejects_invalid_grid_options():
    for option, message in (("delta=0", "DELTA"), ("delta=-1", "DELTA"), ("limit=-1", "LIMIT")):
        with pytest.raises(CodegenError, match=message):
            run_sas(
                data_step("1 10\n3 20")
                + f"proc expand data=src out=expanded {option}; id t; var y; run;"
            )


def test_proc_expand_full_compile_and_run_pipeline():
    source = data_step("0 4\n2 8", "t y") + """
        proc expand data=src out=expanded method=linear delta=1;
          id t;
          var y;
        run;
        proc print data=expanded noobs;
        run;
    """
    code = compile_source(source)
    namespace: dict = {}
    exec(compile(code, "<pipeline>", "exec"), namespace)
    assert list(namespace["_DS"]["expanded"]["y"]) == pytest.approx([4, 6, 8])


def test_proc_expand_accepts_output_out_statement():
    ds = run_sas(
        data_step("1 10\n3 20")
        + """
        proc expand data=src method=linear delta=1;
          id t;
          var y;
          output out=expanded;
        run;
        """
    )
    assert list(ds["expanded"]["y"]) == pytest.approx([10, 15, 20])

"""Regression tests for compile-time rejection of unsupported PROC steps.

An unsupported PROC used to be compiled into a generated function whose body
was ``raise NotImplementedError(...)``. That made ``sasc --check`` report OK
for a program it could never actually run, and pushed the failure to runtime:
a program whose only mistake was a misspelled procedure name would compile,
run several steps, and then die partway through.

Unsupported PROCs are now a CodegenError at compile time, which is what
``--check`` is documented to catch. This matters most for names that look
like a supported one -- ``proc printo`` for ``proc printto``, or
``proc mean`` for ``proc means`` -- because those are silent until the run.
"""

import pytest

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse


def compile_sas(source: str) -> str:
    return generate(parse(MacroProcessor().expand(source)))


# --- unsupported names are compile-time errors ---

def test_unknown_proc_is_a_codegen_error():
    with pytest.raises(CodegenError, match="PROC BOGUS is not supported"):
        compile_sas("proc bogus data=a; run;")


def test_near_miss_proc_names_are_rejected():
    """The near-miss cases are the ones that previously ran silently."""
    for src, expected in [
        ("proc printo print=x; run;", "PROC PRINTO"),
        ("proc mean data=a; run;", "PROC MEAN"),
        ("proc print2 data=a; run;", "PROC PRINT2"),
        ("proc freqs data=a; run;", "PROC FREQS"),
    ]:
        with pytest.raises(CodegenError, match=expected):
            compile_sas(src)


def test_error_names_the_proc_in_uppercase():
    with pytest.raises(CodegenError) as exc:
        compile_sas("proc zzzz; run;")
    assert "PROC ZZZZ" in str(exc.value)


# --- supported neighbours still compile ---

@pytest.mark.parametrize(
    "src",
    [
        "proc printto print=listing.lst new; run;",
        "proc printto log=mylog.log new; run;",
        "proc printto; run;",
        "proc means data=a n mean; run;",
        "proc summary data=a n; run;",
        "proc print data=a; run;",
        "proc freq data=a; run;",
    ],
)
def test_supported_procs_still_compile(src):
    assert compile_sas(src)


# --- the failure is not deferred into the generated program ---

def test_no_runtime_notimplementederror_is_emitted():
    with pytest.raises(CodegenError):
        compile_sas("proc bogus; run;")
    # And the supported case emits a real call, not a raise.
    py = compile_sas("proc printto print=listing.lst new; run;")
    assert "proc_printto(" in py
    assert "NotImplementedError" not in py


# --- --check surfaces it without running ---

def test_cli_check_reports_unsupported_proc(tmp_path, capsys):
    from sas_compiler.cli import main

    src = tmp_path / "bad.sas"
    src.write_text("data a; x=1; run;\nproc bogus data=a; run;\n")
    code = main([str(src), "--check"])
    assert code == 1
    err = capsys.readouterr().err
    assert "PROC BOGUS is not supported" in err


def test_cli_check_accepts_supported_proc(tmp_path):
    from sas_compiler.cli import main

    src = tmp_path / "ok.sas"
    src.write_text("data a; x=1; run;\nproc means data=a n; run;\n")
    assert main([str(src), "--check"]) == 0


def test_compile_source_raises_for_unsupported_proc():
    with pytest.raises(CodegenError, match="not supported"):
        compile_source("proc bogus; run;")

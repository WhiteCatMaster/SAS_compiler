"""Bounded runtime macro-session behavior for SYMPUT and EXECUTE.

These tests exercise the public compile_source() path.  Macro expansion for a
normal source program still happens ahead of execution; the session is shared
only by the runtime snippets drained from that one program.
"""
import math

import sas_compiler.runtime as sr
from sas_compiler import compile_source


def run_sas(source: str) -> dict:
    code = compile_source(source)
    namespace = {}
    exec(compile(code, "<macro-session-test>", "exec"), namespace)
    return namespace["_DS"]


def setup_function(_fn):
    # Keep the compatibility queue clean if a previous test aborts midway
    # through a generated step.  Normal generated code uses the active
    # session's queue, which is the same object as this alias.
    sr._EXECUTE_QUEUE.clear()


def test_symput_and_queued_definitions_share_one_session():
    src = """
    data _null_;
      call symput('runtime_value', '21');
      call execute('%let doubled = %eval(&runtime_value * 2); data work.macro_result; value = &doubled; run;');
      call execute('%macro queued_macro; data work.definition_result; value = 7; %mend queued_macro;');
      call execute('%queued_macro;');
    run;
    """
    ds = run_sas(src)
    assert ds["macro_result"]["value"].iloc[0] == 42.0
    assert ds["definition_result"]["value"].iloc[0] == 7.0


def test_nested_execute_keeps_fifo_order_and_macro_state():
    src = """
    data _null_;
      call execute('%let order = 1; data work.first; value = &order; run;');
      call execute('data work.outer; call execute("%let order = %eval(&order + 1); data work.second; value = &order; run;"); run;');
      call execute('%let order = %eval(&order + 1); data work.third; value = &order; run;');
    run;
    """
    ds = run_sas(src)
    # The nested snippet is appended while ``outer`` runs, so it executes
    # before the already-queued third snippet.  Its %LET is visible to that
    # later snippet as well.
    assert ds["first"]["value"].iloc[0] == 1.0
    assert ds["second"]["value"].iloc[0] == 2.0
    assert ds["third"]["value"].iloc[0] == 3.0


def test_independently_compiled_programs_have_isolated_macro_sessions():
    run_sas("data _null_; call symput('leak', 'one'); run;")

    ds = run_sas("""
    data _null_;
      call execute('data work.isolated; value = &leak; run;');
    run;
    """)
    assert "isolated" in ds
    assert math.isnan(float(ds["isolated"]["value"].iloc[0]))


def test_call_symget_reads_the_runtime_session_value():
    ds = run_sas("""
    data _null_;
      call symput('runtime_name', 'ada');
    run;
    data work.readback;
      call symget('runtime_name', value);
      output;
    run;
    """)
    assert ds["readback"]["value"].iloc[0] == "ada"

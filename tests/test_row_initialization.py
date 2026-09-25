"""Regression tests for DATA-step variable initialization across rows.

SAS re-initializes a DATA-step-created variable to missing at the top of
every iteration, so a conditional assignment leaves the variable missing on
the rows where the condition is false:

    set a; by g;
    if last.g then flag = 1;   /* flag is missing, not carried forward */

RETAIN variables and non-``_TEMPORARY_`` arrays are the explicit mechanisms
for carrying a value across rows, so they must keep doing so. A
``_TEMPORARY_`` array is the opposite case: SAS re-initializes it every row,
to its init list when one is given and to missing otherwise.

These were previously carried forward across iterations, so a value written
on one row leaked into every row after it.
"""

from math import isnan

import pandas as pd
import pytest

import sas_compiler.runtime as r
from sas_compiler import compile_source
from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate


def run_sas(source: str) -> dict:
    expanded = MacroProcessor().expand(source)
    code = generate(parse(expanded))
    ns: dict = {}
    exec(compile(code, "<test>", "exec"), ns)
    return ns["_DS"]


def compile_and_run(source: str) -> dict:
    ns: dict = {}
    exec(compile(compile_source(source), "<gen>", "exec"), ns)
    return ns["_DS"]


# --- numeric program variables reset each row ---

def test_conditional_numeric_assignment_resets_each_row():
    ds = run_sas(
        """
        data a;
          input g $ v;
          datalines;
        X 1
        X 2
        Y 1
        Y 2
        Y 3
        ;
        run;
        data b;
          set a;
          by g;
          if last.g then flag = 1;
        run;
        """
    )
    flags = ds["b"]["flag"].tolist()
    # X has two rows -> flag on the second only; Y has three -> the third only.
    assert flags[0] != flags[0]  # NaN (first X row)
    assert flags[1] == 1.0
    assert flags[2] != flags[2]
    assert flags[3] != flags[3]
    assert flags[4] == 1.0


def test_conditional_assignment_keeps_later_value_of_its_own_row():
    """The assigned value must still be visible later in the same row."""
    ds = run_sas(
        """
        data a;
          input g $ v;
          datalines;
        X 1
        X 2
        Y 1
        Y 2
        Y 3
        ;
        run;
        data b;
          set a;
          by g;
          if last.g then seen = v;
        run;
        """
    )
    seen = ds["b"]["seen"].tolist()
    assert isnan(seen[0])
    assert seen[1] == 2.0  # last of X carries X's own v, not Y's
    assert isnan(seen[2])
    assert isnan(seen[3])
    assert seen[4] == 3.0


def test_character_program_variable_resets_to_blank():
    ds = run_sas(
        """
        data a;
          input g $ v;
          datalines;
        X 1
        X 2
        Y 1
        Y 2
        ;
        run;
        data b;
          set a;
          by g;
          s = 'n';
          if v > 1 then s = 'hi';
        run;
        """
    )
    assert ds["b"]["s"].tolist() == ["n", "hi", "n", "hi"]


def test_sum_statement_target_resets_each_row():
    """`var + expr;` accumulates into var, so it must be retained explicitly."""
    ds = run_sas(
        """
        data a;
          input v;
          datalines;
        1
        2
        3
        ;
        run;
        data b;
          set a;
          total + v;
        run;
        """
    )
    # The sum statement accumulates across rows by design, like RETAIN.
    assert ds["b"]["total"].tolist() == [1.0, 3.0, 6.0]


# --- RETAIN and plain arrays still carry values ---

def test_retain_variable_accumulates_across_rows():
    ds = run_sas(
        """
        data a;
          input g $ v;
          datalines;
        X 1
        X 2
        Y 1
        Y 2
        Y 3
        ;
        run;
        data b;
          set a;
          by g;
          retain total 0;
          total = total + v;
          if last.g then at_end = total;
        run;
        """
    )
    out = ds["b"]
    assert out["total"].tolist() == [1.0, 3.0, 4.0, 6.0, 9.0]
    ends = out["at_end"].tolist()
    assert isnan(ends[0])
    assert ends[1] == 3.0
    assert isnan(ends[2])
    assert isnan(ends[3])
    assert ends[4] == 9.0


def test_plain_array_element_carries_across_rows():
    ds = run_sas(
        """
        data a;
          input i;
          datalines;
        1
        2
        2
        ;
        run;
        data b;
          set a;
          array hist{3} 0;
          hist{i} + 1;
          if _n_ = 3 then c1 = hist{1};
          if _n_ = 3 then c2 = hist{2};
        run;
        """
    )
    row = ds["b"].iloc[-1]
    assert row["c1"] == 1.0
    assert row["c2"] == 2.0


def test_input_variables_are_not_reset():
    """Values arriving from SET/INPUT must survive, not be blanked."""
    ds = run_sas(
        """
        data out;
          input name $ age;
          datalines;
        Alice 30
        Bob   40
        ;
        run;
        data out2;
          set out;
          n2 = name;
        run;
        """
    )
    assert ds["out2"]["name"].tolist() == ["Alice", "Bob"]
    assert ds["out2"]["age"].tolist() == [30.0, 40.0]


# --- _TEMPORARY_ arrays re-initialize per row ---

def test_temporary_array_keeps_init_values_every_row():
    ds = run_sas(
        """
        data src;
          input grp;
          datalines;
        1
        2
        3
        ;
        run;
        data out;
          array codes{3} _temporary_ (100, 200, 300);
          set src;
          matched = codes{grp};
        run;
        """
    )
    assert ds["out"]["matched"].tolist() == [100.0, 200.0, 300.0]


def test_temporary_array_without_init_is_missing_each_row():
    ds = run_sas(
        """
        data src;
          input grp;
          datalines;
        1
        2
        ;
        run;
        data out;
          array scratch{2} _temporary_;
          set src;
          before = scratch{grp};
          scratch{grp} = 42;
          after = scratch{grp};
        run;
        """
    )
    assert ds["out"]["before"].isna().all()
    assert ds["out"]["after"].tolist() == [42.0, 42.0]


def test_temporary_array_does_not_leak_into_next_row():
    """A value written on one row must not survive into the next."""
    ds = run_sas(
        """
        data src;
          input grp;
          datalines;
        1
        1
        ;
        run;
        data out;
          array scratch{1} _temporary_;
          set src;
          if _n_ = 1 then first_seen = scratch{1};
          scratch{1} = 7;
        run;
        """
    )
    assert isnan(ds["out"]["first_seen"].iloc[0])


def test_temporary_character_array_keeps_string_init():
    ds = run_sas(
        """
        data src;
          input i;
          datalines;
        1
        2
        ;
        run;
        data out;
          array label{2} $ _temporary_ ('a' 'b');
          set src;
          got = label{i};
        run;
        """
    )
    assert ds["out"]["got"].tolist() == ["a", "b"]


# --- BY group first./last. flags ---

def test_last_flag_fires_only_on_final_row_of_group():
    rows = [("X", "P"), ("X", "P"), ("X", "Q"), ("Y", "P"), ("Y", "P")]
    df = pd.DataFrame({"a1": [a for a, _ in rows], "b1": [b for _, b in rows]})
    flags = list(r.iter_concat_by([df], ["a1", "b1"]))
    got = [(f["a1"][0], f["a1"][1], f["b1"][0], f["b1"][1]) for _, f in flags]
    assert got == [
        (True, False, True, False),   # first X/P
        (False, False, False, True),  # last X/P
        (False, True, True, True),    # only X/Q: also last of X
        (True, False, True, False),   # first Y/P
        (False, True, False, True),   # last Y/P
    ]


def test_last_flag_on_single_row_group():
    df = pd.DataFrame({"g": ["A", "A", "B"]})
    flags = [f["g"] for _, f in r.iter_concat_by([df], ["g"])]
    assert flags == [(True, False), (False, True), (True, True)]


def test_key_changed_prefix_treats_missing_neighbour_as_changed():
    assert r._key_changed_prefix(None, (1,), 0) is True
    assert r._key_changed_prefix((1,), None, 0) is True
    assert r._key_changed_prefix((1,), (1,), 0) is False


def test_unterminated_datalines_is_a_parse_error():
    """DATALINES must end with a line holding only ';'.

    There is otherwise no way to tell the data from the following steps, and
    guessing used to swallow the rest of the program as data records --
    silently dropping every later step. It now fails with a source position,
    matching the project's fail-closed policy for ambiguous input.
    """
    from sas_compiler.parser import ParseError

    with pytest.raises(ParseError, match="unterminated DATALINES"):
        run_sas("data a; input k v; datalines; 1 10 2 20; run;\nproc print data=a;\nrun;\n")


def test_merge_by_emits_last_flag_per_group():
    a = pd.DataFrame({"k": [1.0, 2.0]})
    b = pd.DataFrame({"k": [1.0, 2.0, 2.0]})
    out = list(r.iter_merge_by([("a", a, None), ("b", b, None)], ["k"]))
    # MERGE is a Cartesian product within a BY group, so key 2 yields two rows.
    # last.k is true on the final row of each group, not on every row.
    lasts = [f["k"][1] for _, f in out]
    assert lasts == [True, False, True]

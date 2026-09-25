"""Regression tests for unquoted path/URL PROC option values.

SAS lets a file-valued option be written unquoted, e.g.

    proc export data=a outfile=/tmp/out.csv dbms=csv; run;
    proc http url=http://host:8080/api out=/tmp/r.json method=get; run;

Those values contain '/', ':', and '.', which the lexer splits into separate
tokens, and the lexer discards the whitespace that separates one option from
the next. A single-token read therefore truncated the value at the first
separator -- `outfile=/tmp/x.csv` became the filename `/` and raised
``IsADirectoryError``, while `url=http://host/p` became just `http`.

The value is now read from the raw source between the '=' and the next
whitespace, which is SAS's own rule. Quoted values are still taken as a
single STRING token, and non-path options keep their previous behavior.
"""

import pytest

from sas_compiler.ast_nodes import ProcStep
from sas_compiler.parser import parse


def proc_options(source: str) -> dict:
    program = parse(source)
    for step in program.steps:
        if isinstance(step, ProcStep):
            return step.options
    raise AssertionError("no PROC step parsed")


# --- unquoted absolute paths ---

def test_outfile_path_is_read_whole():
    opts = proc_options("proc export data=a outfile=/tmp/x.csv dbms=csv; run;")
    assert opts["outfile"] == "/tmp/x.csv"
    assert opts["dbms"] == "csv"
    assert opts["data"] == "a"


def test_datafile_path_is_read_whole():
    opts = proc_options("proc import datafile=/tmp/i.csv out=b dbms=csv; run;")
    assert opts["datafile"] == "/tmp/i.csv"
    assert opts["out"] == "b"


def test_relative_path_with_extension():
    opts = proc_options("proc json out=./sub/o.json pretty; run;")
    assert opts["out"] == "./sub/o.json"
    assert opts["pretty"] is True


# --- unquoted URLs ---

def test_url_is_read_whole():
    opts = proc_options(
        "proc http url=http://127.0.0.1:8080/api out=/tmp/r.json method=get; run;"
    )
    assert opts["url"] == "http://127.0.0.1:8080/api"
    assert opts["out"] == "/tmp/r.json"
    assert opts["method"] == "get"


def test_file_scheme_url():
    opts = proc_options("proc http url=file://src.json out=o.json method=post; run;")
    assert opts["url"] == "file://src.json"
    assert opts["method"] == "post"


# --- quoting still works, and the following option survives ---

def test_quoted_path_is_a_single_token():
    opts = proc_options('proc export data=a outfile="/tmp/q.csv" dbms=csv; run;')
    assert opts["outfile"] == "/tmp/q.csv"
    assert opts["dbms"] == "csv"


# --- dataset-valued options are not confused with paths ---

def test_out_dataset_name_is_not_a_path():
    opts = proc_options("proc rank data=a out=r; run;")
    assert opts["out"] == "r"


def test_out_dataset_name_with_libref():
    opts = proc_options("proc sort data=a out=work.sorted; run;")
    assert opts["out"] == "work.sorted"


def test_trailing_terminator_is_not_part_of_the_value():
    opts = proc_options("proc sort data=a out=s ; run;")
    assert opts["out"] == "s"


# --- options with no path are untouched ---

def test_non_path_options_unchanged():
    opts = proc_options("proc means data=a n mean std; run;")
    assert opts == {"data": "a", "n": True, "mean": True, "std": True}


def test_printto_list_name():
    opts = proc_options("proc printto print=lst new; run;")
    assert opts["print"] == "lst"
    assert opts["new"] is True


# --- end to end: export then import round-trips through a real file ---

def test_export_import_round_trip_with_unquoted_path(tmp_path, capsys):
    from sas_compiler import compile_source

    out_csv = tmp_path / "round.csv"
    source = (
        "data src;\n"
        "  input x;\n"
        "  datalines;\n"
        "1\n"
        "2\n"
        ";\n"
        "run;\n"
        f"proc export data=src outfile={out_csv} dbms=csv;\n"
        "run;\n"
        "data back;\n"
        f"  infile \"{out_csv}\" dlm=',' firstobs=2;\n"
        "  input x;\n"
        "run;\n"
    )
    ns: dict = {}
    exec(compile(compile_source(source), "<gen>", "exec"), ns)
    assert out_csv.exists()
    assert ns["_DS"]["back"]["x"].tolist() == [1.0, 2.0]

import json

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


def check_sas(source: str):
    """Parse + validate code generation without executing."""
    expanded = MacroProcessor().expand(source)
    prog = parse(expanded)
    return generate(prog)


_DATA = """
data people;
  input name $ age;
  datalines;
Alice 30
Bob 45
;
run;
"""


def test_json_export_pretty(tmp_path):
    out = tmp_path / "people.json"
    run_sas(_DATA + f'proc json out="{out}" pretty; export people; run;\n')
    payload = json.loads(out.read_text())
    assert [r["name"] for r in payload["people"]] == ["Alice", "Bob"]
    assert payload["people"][0]["age"] == 30


def test_json_missing_becomes_null(tmp_path):
    out = tmp_path / "m.json"
    run_sas(
        "data m; input x; datalines;\n1\n.\n;\nrun;\n"
        f'proc json out="{out}"; export m; run;\n'
    )
    payload = json.loads(out.read_text())
    assert payload["m"][1]["x"] is None


def test_json_multiple_exports(tmp_path):
    out = tmp_path / "multi.json"
    run_sas(_DATA + f'proc json out="{out}"; export people people; run;\n')
    payload = json.loads(out.read_text())
    assert set(payload) == {"people"}


def test_json_requires_out():
    with pytest.raises(CodegenError):
        check_sas(_DATA + "proc json; export people; run;\n")


def test_json_requires_export():
    with pytest.raises(CodegenError):
        check_sas(_DATA + 'proc json out="x.json"; run;\n')


def test_json_unknown_statement_rejected(tmp_path):
    with pytest.raises(CodegenError):
        check_sas(_DATA + f'proc json out="{tmp_path}/x.json"; import people; run;\n')

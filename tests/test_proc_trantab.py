import pytest

from sas_compiler.macro import MacroProcessor
from sas_compiler.parser import parse
from sas_compiler.codegen import generate, CodegenError
import sas_compiler.runtime as runtime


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


def test_trantab_named_table_is_available_to_later_data_step(capsys):
    ds = run_sas(
        "proc trantab;\n"
        "  translate swap ('abc') to ('xyz');\n"
        "run;\n"
        "data out;\n"
        "  x = translate('abc', 'swap');\n"
        "  y = translate('a-c', '123', 'a-c');\n"
        "run;\n"
    )
    assert list(ds["out"]["x"]) == ["xyz"]
    assert list(ds["out"]["y"]) == ["123"]
    assert "PROC TRANTAB defined translation table SWAP" in capsys.readouterr().out


def test_trantab_table_can_drive_a_later_sort(capsys):
    ds = run_sas(
        "data words; input word $; datalines;\nb\na\nc\n;\nrun;\n"
        "proc trantab; translate upper ('abc') to ('ABC'); run;\n"
        "proc sort data=words sortseq=upper out=sorted; by word; run;\n"
    )
    assert list(ds["sorted"]["word"]) == ["a", "b", "c"]
    assert "PROC TRANTAB defined" in capsys.readouterr().out


def test_trantab_accepts_full_256_position_mapping():
    registry = {}
    source = "a" * 256
    target = "b" * 256
    runtime.proc_trantab("full", source, target, registry=registry)
    assert len(registry["full"]["table"]) == 256
    assert runtime.translate("aaa", "full", registry=registry) == "bbb"


def test_trantab_rejects_unknown_statement():
    with pytest.raises(CodegenError, match="TRANSLATE"):
        check_sas("proc trantab; clear; run;\n")


def test_trantab_rejects_oversized_mapping():
    with pytest.raises(CodegenError, match="256"):
        check_sas(
            "proc trantab; translate ('" + "a" * 257 + "') to ('b'); run;\n"
        )

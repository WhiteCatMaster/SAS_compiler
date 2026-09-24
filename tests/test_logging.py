from sas_compiler import compile_source
from sas_compiler import runtime as _runtime
from sas_compiler.cli import main as cli_main


def test_cli_run_writes_sas_style_log_file(tmp_path, capsys):
    source = tmp_path / "program.sas"
    source.write_text(
        "data people;\n"
        "  input name $ age;\n"
        "  datalines;\n"
        "Alice 30\n"
        "Bob 45\n"
        ";\n"
        "run;\n"
        "proc print data=people;\n"
        "run;\n"
    )
    log = tmp_path / "program.log"

    assert cli_main([str(source), "--run", "--log", str(log)]) == 0
    listing = capsys.readouterr().out
    log_text = log.read_text()

    assert "1: DATA WORK.PEOPLE;" in listing
    assert "NOTE: 2 observations saved in WORK.PEOPLE." in listing
    assert "2: PROC PRINT DATA=WORK.PEOPLE;" in listing
    assert "1: DATA WORK.PEOPLE;" in log_text
    assert "NOTE: 2 observations saved in WORK.PEOPLE." in log_text
    # The log contains diagnostics, not the procedure's table body.
    assert "Alice" not in log_text


def test_cli_log_captures_compile_errors(tmp_path, capsys):
    source = tmp_path / "bad.sas"
    source.write_text("proc freq data=x; tables g / nlevels=0; run;\n")
    log = tmp_path / "bad.log"

    assert cli_main([str(source), "--run", "--log", str(log)]) == 1
    assert "ERROR:" in log.read_text()
    assert "error:" in capsys.readouterr().err


def test_embedded_log_is_opt_in_and_can_be_silent(tmp_path):
    log = tmp_path / "embedded.log"
    source = """
    data x;
      x = 1;
      output;
    run;
    """

    _runtime.configure_log(str(log), echo=False)
    try:
        namespace = {}
        exec(compile(compile_source(source), "<embedded>", "exec"), namespace)
    finally:
        _runtime.close_log()

    text = log.read_text()
    assert "1: DATA WORK.X;" in text
    assert "NOTE: 1 observation saved in WORK.X." in text


def test_put_to_log_is_in_log_file_and_stdout_when_echoed(tmp_path, capsys):
    log = tmp_path / "put.log"
    source = """
    data _null_;
      put "from put";
    run;
    """

    _runtime.configure_log(str(log), echo=True)
    try:
        namespace = {}
        exec(compile(compile_source(source), "<put>", "exec"), namespace)
    finally:
        _runtime.close_log()

    assert "from put" in capsys.readouterr().out
    assert "from put" in log.read_text()

"""End-to-end tests for the focused PROC VAR metadata subset.

The implementation intentionally reports only metadata that this runtime can
honestly provide: position/name/type, observed character width (or SAS's
8-byte numeric convention), labels, and formats.  LABEL and FORMAT statements
can override the corresponding existing maps; LENGTH and INFORMAT are parsed
but rejected explicitly because the runtime does not retain those descriptor
attributes.
"""
from __future__ import annotations

import pandas as pd
import pytest

from sas_compiler import compile_source
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.parser import ParseError, parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS, returning its generated namespace."""
    namespace: dict = {}
    exec(compile(compile_source(source), "<test_proc_var>", "exec"), namespace)
    return namespace


def source_with_people() -> str:
    return """
data people;
  input name $ age score;
  label name = "Person name" age = "Age in years";
  format age comma8.1 score best.;
  datalines;
Alice 30 1.25
Bob 41 2.50
;
run;
"""


def test_proc_var_writes_one_metadata_row_per_column_and_preserves_maps(capsys):
    namespace = run_sas(
        source_with_people()
        + """
proc var data=people;
  output out=metadata;
run;
"""
    )
    report = capsys.readouterr().out
    assert "The VAR Procedure" in report

    metadata = namespace["_DS"]["metadata"]
    assert list(metadata.columns) == [
        "position", "name", "type", "length", "label", "format"
    ]
    assert metadata["position"].tolist() == [1, 2, 3]
    assert metadata["name"].tolist() == ["name", "age", "score"]
    assert metadata["type"].tolist() == ["char", "num", "num"]
    assert metadata.loc[metadata["name"] == "name", "length"].item() == 5
    assert metadata.loc[metadata["name"] == "age", "length"].item() == 8
    assert metadata.loc[metadata["name"] == "name", "label"].item() == "Person name"
    assert metadata.loc[metadata["name"] == "age", "format"].item() == "comma8.1"
    assert metadata.loc[metadata["name"] == "score", "format"].item() == "best."
    # A report without statement overrides reads the existing maps and does
    # not mutate them.
    assert namespace["_LBL"]["people"]["age"] == "Age in years"
    assert namespace["_FMT"]["people"]["age"] == "comma8.1"


def test_metadata_survives_a_plain_set_copy(capsys):
    namespace = run_sas(
        """
data original;
  input name $ value;
  label name = "Copied name" value = "Copied value";
  format value comma8.1;
  datalines;
A 1
B 2
;
run;
data copied;
  set original;
run;
proc var data=copied noprint;
  output out=metadata;
run;
"""
    )
    assert capsys.readouterr().out == ""
    metadata = namespace["_DS"]["metadata"].set_index("name")
    assert metadata.loc["name", "label"] == "Copied name"
    assert metadata.loc["value", "format"] == "comma8.1"


def test_label_format_overrides_and_noprint(capsys):
    namespace = run_sas(
        source_with_people()
        + """
proc var data=people noprint;
  label age = "Age (years)";
  format age best12.;
  output out=updated_metadata;
run;
"""
    )
    assert capsys.readouterr().out == ""

    metadata = namespace["_DS"]["updated_metadata"]
    age = metadata.loc[metadata["name"] == "age"].iloc[0]
    assert age["label"] == "Age (years)"
    assert str(age["format"]).startswith("best12")
    # PROC VAR is a read-only descriptor report; statement overrides do not
    # rewrite the source dataset's metadata maps.
    assert namespace["_LBL"]["people"]["age"] == "Age in years"
    assert namespace["_FMT"]["people"]["age"] == "comma8.1"


def test_out_alias_on_proc_statement_is_supported(capsys):
    namespace = run_sas(
        """
data d;
  input x;
  datalines;
1
;
run;
proc var data=d out=meta noprint;
run;
"""
    )
    assert capsys.readouterr().out == ""
    assert namespace["_DS"]["meta"]["name"].tolist() == ["x"]
    assert namespace["_DS"]["meta"]["type"].tolist() == ["num"]


def test_character_length_is_observed_width_and_empty_character_is_one(capsys):
    namespace = run_sas(
        """
data d;
  input short $ empty $;
  datalines;
a
;
run;
proc var data=d noprint;
  output out=meta;
run;
"""
    )
    capsys.readouterr()
    metadata = namespace["_DS"]["meta"].set_index("name")
    assert metadata.loc["short", "type"] == "char"
    assert metadata.loc["short", "length"] == 1
    assert metadata.loc["empty", "length"] == 1


def test_explicit_metadata_name_must_exist_at_runtime():
    with pytest.raises(RuntimeError, match="FORMAT statement names variable"):
        run_sas(
            """
data d;
  x = 1;
run;
proc var data=d noprint;
  format missing best.;
  output out=meta;
run;
"""
        )


def test_missing_data_is_rejected():
    with pytest.raises(CodegenError, match="requires DATA="):
        generate(parse("proc var; run;"))


def test_unknown_statement_and_option_are_not_ignored():
    with pytest.raises(CodegenError, match="statement BY is not supported"):
        generate(parse("proc var data=d; by x; run;"))
    with pytest.raises(CodegenError, match="does not support option FOO"):
        generate(parse("proc var data=d foo=bar; run;"))


def test_duplicate_metadata_names_are_rejected():
    with pytest.raises(CodegenError, match="duplicate variable name 'x'"):
        generate(parse('proc var data=d; label x="one" x="two"; run;'))
    with pytest.raises(CodegenError, match="duplicate variable name 'x'"):
        generate(parse("proc var data=d; format x best. x comma8.; run;"))


def test_unsupported_length_and_informat_are_explicit_errors():
    with pytest.raises(CodegenError, match="LENGTH statements are not supported"):
        generate(parse("proc var data=d; length x 12; run;"))
    with pytest.raises(CodegenError, match="INFORMAT statements are not supported"):
        generate(parse("proc var data=d; informat x date9.; run;"))


def test_malformed_metadata_statements_fail_at_parse_time():
    with pytest.raises(ParseError, match="quoted label"):
        parse("proc var data=d; label x=oops; run;")
    with pytest.raises(ParseError, match="variables without a format"):
        parse("proc var data=d; format x; run;")


def test_runtime_helper_is_available_for_direct_metadata_use(capsys):
    from sas_compiler.runtime import proc_var_metadata

    frame = pd.DataFrame({"n": [1.0], "s": ["abc"]})
    result = proc_var_metadata(
        frame,
        formats={"n": "best."},
        labels={"s": "text"},
        dataset_name="direct",
    )
    assert result.to_dict("records") == [
        {"position": 1, "name": "n", "type": "num", "length": 8,
         "label": "", "format": "best."},
        {"position": 2, "name": "s", "type": "char", "length": 3,
         "label": "text", "format": ""},
    ]
    assert "The VAR Procedure" in capsys.readouterr().out

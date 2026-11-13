"""Focused coverage for the deliberately scoped PROC CATALOG implementation."""

import pytest

from sas_compiler import compile_source
from sas_compiler.ast_nodes import CatalogAction
from sas_compiler.codegen import CodegenError, generate
from sas_compiler.parser import ParseError, parse


def run_sas(source: str) -> dict:
    """Compile and execute SAS, returning the generated namespace."""
    code = compile_source(source)
    namespace: dict = {}
    exec(compile(code, "<proc-catalog-test>", "exec"), namespace)
    return namespace


def execute_with_output(source: str, capsys) -> tuple[dict, str]:
    namespace = run_sas(source)
    return namespace, capsys.readouterr().out


def test_contents_lists_current_work_datasets(capsys):
    source = """
    data alpha beta;
      value = 1;
      output;
    run;
    proc catalog catalog=work;
      contents;
    run;
    """
    namespace, output = execute_with_output(source, capsys)

    assert "Contents of Catalog WORK" in output
    assert "alpha" in output and "beta" in output
    assert "DATASET" in output and "2" in output
    assert set(namespace["_DS"]) == {"alpha", "beta"}


def test_contents_out_and_catalog_option_aliases(capsys):
    source = """
    data one two;
      value = 1;
      run;
    proc catalog cat=work.formats et=dataset;
      contents out=listing;
    run;
    """
    namespace, output = execute_with_output(source, capsys)

    assert "Contents of Catalog WORK.FORMATS" in output
    listing = namespace["_DS"]["listing"]
    assert list(listing.columns) == ["name", "type", "nobs"]
    assert set(listing["name"]) == {"one", "two"}
    assert set(listing["type"]) == {"DATASET"}
    assert listing["nobs"].tolist() == [1, 1]


def test_change_accepts_multiple_pairs_and_entrytype_option():
    source = """
    data first second;
      value = 1;
      run;
    proc catalog catalog=work;
      change first=renamed_first second=renamed_second / et=dataset;
    run;
    """
    namespace = run_sas(source)

    assert set(namespace["_DS"]) == {"renamed_first", "renamed_second"}


def test_rename_alias_is_supported():
    source = """
    data before;
      value = 1;
      run;
    proc catalog catalog=work;
      rename before=after;
    run;
    """
    namespace = run_sas(source)
    assert set(namespace["_DS"]) == {"after"}


def test_delete_removes_dataset_and_its_metadata():
    source = """
    data doomed keep;
      value = 1;
      format value best.;
      label value = "Doomed value";
    run;
    proc catalog catalog=work;
      delete work.doomed;
    run;
    """
    namespace = run_sas(source)

    assert "doomed" not in namespace["_DS"]
    assert "keep" in namespace["_DS"]
    assert "doomed" not in namespace["_FMT"]
    assert "doomed" not in namespace["_LBL"]


def test_change_renames_dataset_metadata_and_updates_default_data(capsys):
    source = """
    data old_name;
      value = 1;
      format value best.;
      label value = "Renamed value";
    run;
    proc catalog catalog=work;
      change old_name=new_name;
    run;
    proc print label;
    run;
    """
    namespace, output = execute_with_output(source, capsys)

    assert "old_name" not in namespace["_DS"]
    assert "new_name" in namespace["_DS"]
    assert "old_name" not in namespace["_FMT"]
    assert "new_name" in namespace["_FMT"]
    assert "old_name" not in namespace["_LBL"]
    assert "new_name" in namespace["_LBL"]
    # The following PROC has no DATA=; the rename must update defaulting.
    assert "Renamed value" in output


def test_actions_execute_in_source_order_and_each_is_emitted_once(capsys):
    source = """
    data first second third;
      value = 1;
      run;
    proc catalog catalog=work;
      contents;
      delete first;
      change second=renamed;
      contents;
      delete renamed;
    run;
    """
    code = compile_source(source)
    namespace: dict = {}
    exec(compile(code, "<proc-catalog-test>", "exec"), namespace)
    output = capsys.readouterr().out

    assert code.count("_r.proc_catalog_contents(") == 2
    assert code.count("_r.proc_catalog_delete(") == 2
    assert code.count("_r.proc_catalog_change(") == 1
    first_listing, second_listing = output.split("Contents of Catalog WORK")[1:3]
    assert "first" in first_listing and "second" in first_listing
    assert "first" not in second_listing
    assert "renamed" in second_listing
    assert "third" in second_listing
    assert set(namespace["_DS"]) == {"third"}


def test_missing_delete_name_raises_at_runtime_and_does_not_delete_other_names():
    source = """
    data present;
      value = 1;
      run;
    proc catalog catalog=work;
      delete present absent;
    run;
    """
    namespace: dict = {}
    code = compile_source(source)
    with pytest.raises(RuntimeError, match="not found"):
        exec(compile(code, "<proc-catalog-test>", "exec"), namespace)
    assert "present" in namespace["_DS"]
    assert "absent" not in namespace["_DS"]


def test_missing_change_source_and_existing_target_raise_runtime_errors():
    missing_source = """
    data present;
      value = 1;
      run;
    proc catalog catalog=work;
      change absent=other;
    run;
    """
    with pytest.raises(RuntimeError, match="not found"):
        run_sas(missing_source)

    existing_target = """
    data old_name new_name;
      value = 1;
      run;
    proc catalog catalog=work;
      change old_name=new_name;
    run;
    """
    with pytest.raises(RuntimeError, match="already exists"):
        run_sas(existing_target)


def test_non_work_catalog_and_entry_are_rejected_at_compile_time():
    for source in (
        "proc catalog catalog=other; contents; run;",
        "proc catalog catalog=work.other; contents; run;",
    ):
        with pytest.raises(CodegenError, match="only the current WORK catalog"):
            generate(parse(source))

    with pytest.raises(CodegenError, match="current WORK library"):
        generate(parse("proc catalog catalog=work; delete other.table; run;"))


def test_unsupported_actions_and_options_are_not_silently_ignored():
    for source, message in [
        (
            "proc catalog catalog=work; copy out=other; run;",
            "COPY",
        ),
        (
            "proc catalog catalog=work; modify thing (description='x'); run;",
            "MODIFY",
        ),
        (
            "proc catalog catalog=work; delete thing / entrytype=format; run;",
            "ENTRYTYPE=DATASET",
        ),
        (
            "proc catalog catalog=work force; contents; run;",
            "FORCE",
        ),
        (
            "proc catalog catalog=work; contents file='listing.txt'; run;",
            "FILE=",
        ),
    ]:
        with pytest.raises(CodegenError, match=message):
            generate(parse(source))


def test_malformed_names_and_nonwork_action_names_are_clear_errors():
    with pytest.raises(ParseError, match="expected '=' after catalog entry"):
        parse("proc catalog catalog=work; change old_name; run;")

    with pytest.raises(CodegenError, match="requires at least one entry name"):
        generate(parse("proc catalog catalog=work; delete; run;"))


def test_parser_produces_structured_catalog_actions():
    step = parse(
        "proc catalog catalog=work; delete work.old_name; change old_name=new_name; run;"
    ).steps[0]
    assert step.name == "catalog"
    assert [kind for kind, _ in step.clauses] == ["delete", "change"]
    delete_action = step.clauses[0][1]
    change_action = step.clauses[1][1]
    assert isinstance(delete_action, CatalogAction)
    assert delete_action.entries == [("old_name", "work.old_name")]
    assert change_action.changes == [("old_name", "new_name", "old_name", "new_name")]


def test_full_pipeline_with_data_datasets_contents_and_print(capsys):
    source = """
    data source_for_catalog;
      value = 7;
      run;
    data throwaway;
      value = 99;
      run;
    proc datasets library=work nolist;
      delete throwaway;
    run;
    proc catalog catalog=work;
      contents;
      change source_for_catalog=renamed_by_catalog;
    run;
    proc contents data=renamed_by_catalog;
    run;
    proc print data=renamed_by_catalog;
    run;
    """
    namespace, output = execute_with_output(source, capsys)

    assert "throwaway" not in namespace["_DS"]
    assert "source_for_catalog" not in namespace["_DS"]
    assert "renamed_by_catalog" in namespace["_DS"]
    assert "renamed_by_catalog" in output.lower() or "RENAMED_BY_CATALOG" in output
    assert "NOBS=1" in output or "Observations" in output
    assert "7" in output


def test_multiple_run_groups_are_combined_in_source_order(capsys):
    source = """
    data first second;
      value = 1;
      run;
    proc catalog catalog=work;
      contents;
    run;
      delete first;
    run;
      change second=renamed;
    run;
    quit;
    """
    namespace = run_sas(source)
    output = capsys.readouterr().out
    assert set(namespace["_DS"]) == {"renamed"}
    assert output.count("Contents of Catalog WORK") == 1
